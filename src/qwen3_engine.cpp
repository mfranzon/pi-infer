#include "qwen3_engine.hpp"
#include "engine_ops.hpp"
#include "quant.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace pi {

namespace {

void require(bool ok, const std::string &what) {
    if (!ok) throw std::runtime_error("qwen3 engine: " + what);
}

size_t kvBytes(const Qwen3Config &c) { return size_t(c.numLayers) * 2 * c.numKvHeads * c.headDim * sizeof(uint16_t); }

} // namespace

using namespace ops;

Qwen3Engine::Qwen3Engine(const ModelFile &model, Options options)
    : Qwen3Engine(model, options, Qwen3Config::fromJson(model.config())) {}

Qwen3Engine::Qwen3Engine(const ModelFile &model, Options options, Qwen3Config config)
    : Engine(model, options, kvBytes(config)), config_(std::move(config)) {
    const Qwen3Config &c = config_;
    const size_t d = c.hiddenSize, ff = c.intermediateSize, hd = c.headDim;
    const size_t qDim = size_t(c.numHeads) * hd, kvDim = size_t(c.numKvHeads) * hd;
    require(d % 32 == 0 && ff % 32 == 0 && qDim % 32 == 0 && hd % 16 == 0 &&
        c.numHeads / c.numKvHeads <= 64, "unsupported dimensions");

    embed_ = quantizedMatrix(model, "model.embed_tokens.weight", c.vocabSize, d);
    finalNorm_ = loadVector(model, "model.norm.weight", d);
    invFreq_ = invFrequencies(c.ropeTheta, c.headDim / 2, c.headDim);
    const size_t slots = size_t(options_.maxContext);

    for (int i = 0; i < c.numLayers; i++) {
        const std::string p = "model.layers." + std::to_string(i) + ".";
        Layer l;
        l.inputNorm = loadVector(model, p + "input_layernorm.weight", d);
        l.postAttentionNorm = loadVector(model, p + "post_attention_layernorm.weight", d);
        l.qProj = quantizedMatrix(model, p + "self_attn.q_proj.weight", qDim, d);
        l.kProj = quantizedMatrix(model, p + "self_attn.k_proj.weight", kvDim, d);
        l.vProj = quantizedMatrix(model, p + "self_attn.v_proj.weight", kvDim, d);
        l.oProj = quantizedMatrix(model, p + "self_attn.o_proj.weight", d, qDim);
        l.qNorm = loadVector(model, p + "self_attn.q_norm.weight", hd);
        l.kNorm = loadVector(model, p + "self_attn.k_norm.weight", hd);
        l.gateProj = quantizedMatrix(model, p + "mlp.gate_proj.weight", ff, d);
        l.upProj = quantizedMatrix(model, p + "mlp.up_proj.weight", ff, d);
        l.downProj = quantizedMatrix(model, p + "mlp.down_proj.weight", d, ff);
        // not value-initialized: pages are only touched as positions are written
        l.keys.reset(new uint16_t[slots * kvDim]);
        l.values.reset(new uint16_t[slots * kvDim]);
        layers_.push_back(std::move(l));
    }

    const size_t b = options_.batch;
    x_.resize(b * d), h_.resize(b * d), out_.resize(b * d);
    gate_.resize(b * ff), up_.resize(b * ff);
    q_.resize(b * qDim), k_.resize(b * kvDim), v_.resize(b * kvDim), attended_.resize(b * qDim);
    scores_.resize(size_t(c.numKvHeads) * 4 * slots);
    cos_.resize(b * hd / 2), sin_.resize(b * hd / 2);
}

Engine::Checkpoint Qwen3Engine::checkpoint() const {
    Checkpoint c;
    c.position = position_;
    return c;
}

void Qwen3Engine::restore(const Checkpoint &c) {
    require(c.position >= 0 && c.position <= position_, "checkpoint is ahead of the sequence");
    position_ = c.position;
}

size_t Qwen3Engine::kvBytesPerPosition() const { return kvBytes(config_); }

void Qwen3Engine::attention(Layer &l, size_t n) {
    const Qwen3Config &c = config_;
    const size_t hd = c.headDim, half = hd / 2;
    const size_t qDim = size_t(c.numHeads) * hd, kvDim = size_t(c.numKvHeads) * hd;
    const size_t group = c.numHeads / c.numKvHeads;

    products({{&l.qProj, q_.data()}, {&l.kProj, k_.data()}, {&l.vProj, v_.data()}}, h_.data(), n);
    // keys and values of the whole batch first: every token attends to the ones before it
    for (size_t t = 0; t < n; t++) {
        float *k = k_.data() + t * kvDim;
        for (int head = 0; head < c.numKvHeads; head++) {
            rmsnorm(k + head * hd, l.kNorm.data(), hd, c.normEps);
            rope(k + head * hd, cos_.data() + t * half, sin_.data() + t * half, hd);
        }
        const size_t slot = size_t(position_) + t;
        toF16(k, l.keys.get() + slot * kvDim, kvDim);
        toF16(v_.data() + t * kvDim, l.values.get() + slot * kvDim, kvDim);
    }

    const float scale = 1.0f / std::sqrt(float(hd));
    const size_t slots = size_t(options_.maxContext);
    // a KV head and the query heads that share it, per task: its keys and values are read once for all of them
    pool_.parallelFor(
        c.numKvHeads, 1,
        [&](size_t begin, size_t end) {
            for (size_t kvHead = begin; kvHead < end; kvHead++) {
                float *scores = scores_.data() + kvHead * 4 * slots;
                float totals[64];
                for (size_t t = 0; t < n; t++) {
                    float *q = q_.data() + t * qDim + kvHead * group * hd;
                    for (size_t g = 0; g < group; g++) {
                        rmsnorm(q + g * hd, l.qNorm.data(), hd, c.normEps);
                        rope(q + g * hd, cos_.data() + t * half, sin_.data() + t * half, hd);
                    }
                    float *out = attended_.data() + t * qDim + kvHead * group * hd;
                    attendF16(q, group, l.keys.get() + kvHead * hd, l.values.get() + kvHead * hd, 0,
                        size_t(position_) + t + 1, slots, kvDim, hd, scale, scores, out, totals);
                    for (size_t g = 0; g < group; g++) {
                        const float inv = 1.0f / totals[g];
                        for (size_t j = 0; j < hd; j++) out[g * hd + j] *= inv;
                    }
                }
            }
        },
        threadsFor(n));
    products({{&l.oProj, out_.data()}}, attended_.data(), n);
}

std::span<const float> Qwen3Engine::forward(std::span<const int32_t> tokens, Logits logits) {
    const Qwen3Config &c = config_;
    const size_t n = tokens.size(), d = c.hiddenSize, half = c.headDim / 2;
    require(n > 0 && n <= size_t(options_.batch), "batch of " + std::to_string(n) + " tokens");
    require(size_t(position_) + n <= size_t(options_.maxContext),
        "context full (" + std::to_string(options_.maxContext) + " positions)");
    for (size_t t = 0; t < n; t++) {
        require(tokens[t] >= 0 && tokens[t] < c.vocabSize, "token id " + std::to_string(tokens[t]) + " out of range");
        dequantizeRow(embed_.data, embed_.dtype, d, size_t(tokens[t]), x_.data() + t * d);
        ropeTables(position_ + int(t), invFreq_, cos_.data() + t * half, sin_.data() + t * half);
    }

    for (Layer &l : layers_) {
        std::copy(x_.begin(), x_.begin() + n * d, h_.begin());
        rmsnorms(h_.data(), l.inputNorm, n, c.normEps);
        attention(l, n);
        add(x_.data(), out_.data(), n * d);

        std::copy(x_.begin(), x_.begin() + n * d, h_.begin());
        rmsnorms(h_.data(), l.postAttentionNorm, n, c.normEps);
        products({{&l.gateProj, gate_.data()}, {&l.upProj, up_.data()}}, h_.data(), n);
        swiglu(gate_.data(), up_.data(), n, c.intermediateSize);
        products({{&l.downProj, out_.data()}}, gate_.data(), n);
        add(x_.data(), out_.data(), n * d);
    }
    position_ += int(n);
    if (logits == Logits::None) return {};

    // the head (tied to the embedding): for the last token, or for all of them
    const size_t first = logits == Logits::Last ? n - 1 : 0, rows = n - first;
    float *hidden = x_.data() + first * d;
    rmsnorms(hidden, finalNorm_, rows, c.normEps);
    logits_.resize(rows * size_t(c.vocabSize));
    products({{&embed_, logits_.data()}}, hidden, rows);
    return logits_;
}

} // namespace pi
