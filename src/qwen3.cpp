#include "qwen3.hpp"
#include "reference_ops.hpp"

#include <stdexcept>
#include <string>

namespace pi {

namespace {

void require(bool ok, const std::string &what) {
    if (!ok) throw std::runtime_error("qwen3: " + what);
}

int intField(const json::Value &config, const char *key) { return configInt(config, key, "qwen3"); }

// rope_theta at the top level (transformers 4.x configs) or in rope_parameters (5.x).
float readRopeTheta(const json::Value &config) {
    const json::Value *params = config.find("rope_parameters");
    if (params && !params->isNull()) {
        const json::Value *type = params->find("rope_type");
        require(!type || type->asString() == "default", "only default RoPE is supported");
        return static_cast<float>((*params)["rope_theta"].asNumber());
    }
    const json::Value *scaling = config.find("rope_scaling");
    require(!scaling || scaling->isNull(), "rope_scaling is not supported");
    return static_cast<float>(config["rope_theta"].asNumber());
}

} // namespace

Qwen3Config Qwen3Config::fromJson(const json::Value &config) {
    require(config["model_type"].asString() == "qwen3", "model_type is not qwen3");
    Qwen3Config c;
    c.vocabSize = intField(config, "vocab_size");
    c.hiddenSize = intField(config, "hidden_size");
    c.intermediateSize = intField(config, "intermediate_size");
    c.numLayers = intField(config, "num_hidden_layers");
    c.numHeads = intField(config, "num_attention_heads");
    c.numKvHeads = intField(config, "num_key_value_heads");
    const json::Value *headDim = config.find("head_dim");
    c.headDim = headDim && !headDim->isNull() ? intField(config, "head_dim") : c.hiddenSize / c.numHeads;
    c.normEps = static_cast<float>(config["rms_norm_eps"].asNumber());
    c.ropeTheta = readRopeTheta(config);
    require(c.numHeads % c.numKvHeads == 0 && c.headDim % 2 == 0, "head layout");
    require(c.ropeTheta > 0 && c.normEps > 0, "bad rope_theta or rms_norm_eps");
    require(config["hidden_act"].asString() == "silu", "hidden_act is not silu");
    require(!configBool(config, "attention_bias", false), "attention_bias is not supported");
    require(!configBool(config, "use_sliding_window", false), "sliding windows are not supported");
    require(configBool(config, "tie_word_embeddings", false), "only tied embeddings are supported");
    return c;
}

Qwen3Reference::Qwen3Reference(const ModelFile &model, int maxPositions)
    : config_(Qwen3Config::fromJson(model.config())), maxPositions_(maxPositions) {
    const Qwen3Config &c = config_;
    const size_t d = c.hiddenSize, ff = c.intermediateSize, hd = c.headDim;
    const size_t qDim = size_t(c.numHeads) * hd, kvDim = size_t(c.numKvHeads) * hd;
    embed_ = loadMatrix(model, "model.embed_tokens.weight", c.vocabSize, d);
    finalNorm_ = loadVector(model, "model.norm.weight", d);
    invFreq_ = ref::invFrequencies(c.ropeTheta, c.headDim / 2, c.headDim);

    for (int i = 0; i < c.numLayers; i++) {
        const std::string p = "model.layers." + std::to_string(i) + ".";
        Layer l;
        l.inputNorm = loadVector(model, p + "input_layernorm.weight", d);
        l.postAttentionNorm = loadVector(model, p + "post_attention_layernorm.weight", d);
        l.qProj = loadMatrix(model, p + "self_attn.q_proj.weight", qDim, d);
        l.kProj = loadMatrix(model, p + "self_attn.k_proj.weight", kvDim, d);
        l.vProj = loadMatrix(model, p + "self_attn.v_proj.weight", kvDim, d);
        l.oProj = loadMatrix(model, p + "self_attn.o_proj.weight", d, qDim);
        l.qNorm = loadVector(model, p + "self_attn.q_norm.weight", hd);
        l.kNorm = loadVector(model, p + "self_attn.k_norm.weight", hd);
        l.gateProj = loadMatrix(model, p + "mlp.gate_proj.weight", ff, d);
        l.upProj = loadMatrix(model, p + "mlp.up_proj.weight", ff, d);
        l.downProj = loadMatrix(model, p + "mlp.down_proj.weight", d, ff);
        layers_.push_back(std::move(l));
    }
    reset();
}

void Qwen3Reference::product(const Matrix &w, std::span<const float> x, std::span<float> y) {
    ref::product(w, x, y, useKernels, quantized_);
}

void Qwen3Reference::reset() {
    position_ = 0;
    for (Layer &l : layers_) {
        l.keys.clear();
        l.values.clear();
    }
}

void Qwen3Reference::attention(Layer &l, const std::vector<float> &h, std::vector<float> &out) {
    const Qwen3Config &c = config_;
    const size_t hd = c.headDim, kvDim = size_t(c.numKvHeads) * hd, group = c.numHeads / c.numKvHeads;

    std::vector<float> q(size_t(c.numHeads) * hd), k(kvDim), v(kvDim);
    product(l.qProj, h, q);
    product(l.kProj, h, k);
    product(l.vProj, h, v);
    for (int head = 0; head < c.numHeads; head++) {
        std::span<float> qh(q.data() + head * hd, hd);
        ref::rmsnorm(qh, l.qNorm, c.normEps);
        ref::rope(qh, position_, invFreq_);
    }
    for (int head = 0; head < c.numKvHeads; head++) {
        std::span<float> kh(k.data() + head * hd, hd);
        ref::rmsnorm(kh, l.kNorm, c.normEps);
        ref::rope(kh, position_, invFreq_);
    }
    l.keys.insert(l.keys.end(), k.begin(), k.end());
    l.values.insert(l.values.end(), v.begin(), v.end());

    const size_t n = size_t(position_) + 1;
    std::vector<float> attended(size_t(c.numHeads) * hd);
    for (int head = 0; head < c.numHeads; head++) {
        const size_t offset = (head / group) * hd;
        ref::attendHead(q.data() + head * hd, l.keys.data() + offset, l.values.data() + offset, n, kvDim, hd,
            attended.data() + head * hd);
    }
    product(l.oProj, attended, out);
}

std::vector<float> Qwen3Reference::forward(int32_t token, bool computeLogits) {
    const Qwen3Config &c = config_;
    require(token >= 0 && token < c.vocabSize, "token id " + std::to_string(token) + " out of range");
    require(position_ < maxPositions_, "context full (" + std::to_string(maxPositions_) + " positions)");
    const size_t d = c.hiddenSize;

    std::vector<float> x(d), h(d), out(d), gate(c.intermediateSize), up(c.intermediateSize);
    ref::readRow(embed_, size_t(token), x);

    for (int i = 0; i < c.numLayers; i++) {
        Layer &l = layers_[i];
        h = x;
        ref::rmsnorm(h, l.inputNorm, c.normEps);
        attention(l, h, out);
        for (size_t j = 0; j < d; j++) x[j] += out[j];

        h = x;
        ref::rmsnorm(h, l.postAttentionNorm, c.normEps);
        product(l.gateProj, h, gate);
        product(l.upProj, h, up);
        for (size_t j = 0; j < gate.size(); j++) gate[j] = ref::silu(gate[j]) * up[j];
        product(l.downProj, gate, out);
        for (size_t j = 0; j < d; j++) x[j] += out[j];
        if (onLayerOutput) onLayerOutput(i, x);
    }
    position_++;
    if (!computeLogits) return {};

    ref::rmsnorm(x, finalNorm_, c.normEps);
    std::vector<float> logits(c.vocabSize);
    product(embed_, x, logits);
    return logits;
}

} // namespace pi
