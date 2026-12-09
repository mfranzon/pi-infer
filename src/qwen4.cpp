#include "qwen4.hpp"
#include "dtype.hpp"
#include "expert_plan.hpp"
#include "quant.hpp"
#include "reference_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>

namespace pi {

namespace {

void require(bool ok, const std::string &what) {
    if (!ok) throw std::runtime_error("qwen4: " + what);
}

const std::string kPrefix = "model.language_model.";

int intField(const json::Value &config, const char *key) { return configInt(config, key, "qwen4"); }

// HF's Qwen4MoeTextRMSNorm scales by (1 + w): the weight is stored as an offset from 1.
std::vector<float> loadOffsetNorm(const ModelFile &model, const std::string &name, size_t n) {
    std::vector<float> w = loadVector(model, name, n);
    for (float &v : w) v = 1.0f + v;
    return w;
}

// One expert's matrix of a [experts, rows, cols] tensor.
Matrix expertMatrix(const ModelFile &model, const std::string &name, size_t expert, size_t experts, size_t rows, size_t cols) {
    const TensorInfo &t = model.tensor(name);
    require(t.shape == std::vector<uint64_t>{experts, rows, cols}, "unexpected shape of " + name);
    return Matrix{model.data(t) + expert * tensorBytes(t.dtype, {rows, cols}), t.dtype, rows, cols};
}

std::vector<uint64_t> loadI64(const ModelFile &model, const std::string &name, size_t n) {
    const TensorInfo &t = model.tensor(name);
    require(t.dtype == DType::I64 && t.numel() == n, "unexpected " + name);
    std::vector<uint64_t> v(n);
    std::memcpy(v.data(), model.data(t), n * sizeof(uint64_t));
    return v;
}

// rmsnorm of each `group` values with its slice of `weight`.
void groupedRmsnorm(std::span<float> x, std::span<const float> weight, size_t group, float eps) {
    for (size_t g = 0; g < x.size(); g += group) ref::rmsnorm(x.subspan(g, group), weight.subspan(g, group), eps);
}

float softplus(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); } // torch's threshold 20

void l2normalize(std::span<float> x) {
    double sum = 0;
    for (float v : x) sum += double(v) * v;
    const float scale = static_cast<float>(1.0 / std::sqrt(sum + 1e-6));
    for (float &v : x) v *= scale;
}

} // namespace

Qwen4Config Qwen4Config::fromJson(const json::Value &root) {
    require(root["model_type"].asString() == "qwen4_moe", "model_type is not qwen4_moe");
    const json::Value &config = root["text_config"];
    Qwen4Config c;
    c.vocabSize = intField(config, "vocab_size");
    c.hiddenSize = intField(config, "hidden_size");
    c.numLayers = intField(config, "num_hidden_layers");
    c.numHeads = intField(config, "num_attention_heads");
    c.numKvHeads = intField(config, "num_key_value_heads");
    c.headDim = intField(config, "head_dim");
    c.linearKeyHeads = intField(config, "linear_num_key_heads");
    c.linearValueHeads = intField(config, "linear_num_value_heads");
    c.linearKeyDim = intField(config, "linear_key_head_dim");
    c.linearValueDim = intField(config, "linear_value_head_dim");
    c.linearConvKernel = intField(config, "linear_conv_kernel_dim");
    c.numExperts = intField(config, "num_experts");
    c.expertsPerToken = intField(config, "num_experts_per_tok");
    c.moeIntermediate = intField(config, "moe_intermediate_size");
    c.sharedIntermediate = intField(config, "shared_expert_intermediate_size");
    c.normTopK = configBool(config, "norm_topk_prob", true);
    c.hcCount = intField(config, "hc_count");
    c.hcLowRank = intField(config, "hc_lowrank");
    c.indexerBudget = intField(config, "indexer_budget");
    c.normEps = static_cast<float>(config["rms_norm_eps"].asNumber());

    const json::Value &eos = config["eos_token_id"];
    c.eosToken = static_cast<int>(eos.isArray() ? eos[0].asInt() : eos.asInt());

    const json::Value &rope = config["rope_parameters"];
    require(rope["rope_type"].asString() == "default", "only default RoPE is supported");
    c.ropeTheta = static_cast<float>(rope["rope_theta"].asNumber());
    const json::Value *partial = rope.find("partial_rotary_factor");
    const double factor = partial ? partial->asNumber() : 1.0;
    c.rotaryDim = static_cast<int>(c.headDim * factor); // HF: int(head_dim * partial_rotary_factor)

    for (const json::Value &t : config["layer_types"].asArray()) {
        const std::string &type = t.asString();
        require(type == "linear_attention" || type == "full_attention" || type == "indexed_attention",
            "unknown layer type " + type);
        c.fullAttention.push_back(type != "linear_attention");
    }
    require(int(c.fullAttention.size()) == c.numLayers, "layer_types does not match num_hidden_layers");

    const json::Value::Array &ple = config["ple_layer_ids"].asArray();
    require(ple.size() <= 1, "more than one PLE layer is not supported");
    if (!ple.empty()) {
        c.pleLayer = static_cast<int>(ple[0].asInt()) - 1; // one-indexed in the config
        require(c.pleLayer >= 0 && c.pleLayer < c.numLayers && !c.fullAttention[c.pleLayer], "bad ple_layer_ids");
        c.pleEmbedDim = intField(config, "ple_embed_dim");
        c.ngramSize = intField(config, "ngram_size");
        c.headsPerNgram = intField(config, "heads_per_ngram");
        c.pleConvKernel = intField(config, "ple_conv_kernel_size");
        require(c.ngramSize == 2 || c.ngramSize == 3, "ngram_size must be 2 or 3");
        require(c.pleEmbedDim % ((c.ngramSize - 1) * c.headsPerNgram) == 0, "ple_embed_dim does not split into heads");
    }

    require(config["hidden_act"].asString() == "silu", "hidden_act is not silu");
    const json::Value *gate = config.find("output_gate_type");
    require(gate && gate->isString() && gate->asString() == "sigmoid", "output_gate_type must be sigmoid");
    require(!configBool(config, "attention_bias", false), "attention_bias is not supported");
    require(!configBool(root, "tie_word_embeddings", false) && !configBool(config, "tie_word_embeddings", false),
        "tied embeddings are not supported");
    require(c.numHeads % c.numKvHeads == 0 && c.linearValueHeads % c.linearKeyHeads == 0, "head layout");
    require(c.rotaryDim % 2 == 0 && c.rotaryDim <= c.headDim, "bad partial_rotary_factor");
    require(c.expertsPerToken <= c.numExperts, "more experts per token than experts");
    require(c.ropeTheta > 0 && c.normEps > 0, "bad rope_theta or rms_norm_eps");
    return c;
}

void NGramHash::rows(const int64_t hist[3], uint32_t *out) const {
    const int n = int(vocabSizes.size()) / headsPerNgram + 1; // the n-gram size
    // A missing predecessor or an EOS among them turns itself and everything older into EOS; the token's own
    // EOS does not cut its context.
    int64_t c[3] = {hist[0], 0, 0};
    bool cut = false;
    for (int s = 1; s < n; s++) {
        const int64_t t = cut ? -1 : hist[s];
        cut = cut || t < 0 || t == eosToken;
        c[s] = cut ? eosToken : t;
    }
    uint64_t mixed = uint64_t(c[0]) * multipliers[0];
    for (int g = 2; g <= n; g++) {
        mixed ^= uint64_t(c[g - 1]) * multipliers[g - 1];
        for (int h = (g - 2) * headsPerNgram; h < (g - 1) * headsPerNgram; h++)
            out[h] = static_cast<uint32_t>(mixed % vocabSizes[h] + offsets[h]);
    }
}

void NGramTable::readRow(uint64_t row, float *out) const {
    require(!shards.empty(), "the model file has no n-gram table (give its n-gram files)");
    ref::readRow(shards[row / rowsPerShard], row % rowsPerShard, std::span(out, cols));
}

std::string qwen4PlePrefix(const Qwen4Config &c) {
    require(c.pleLayer >= 0, "no PLE layer");
    return kPrefix + "layers." + std::to_string(c.pleLayer) + ".ple.";
}

NGramTable loadNGramTable(const ModelFile &model, const Qwen4Config &c) {
    const std::string p = qwen4PlePrefix(c) + "ple_embedding.";
    const size_t heads = size_t(c.ngramSize - 1) * c.headsPerNgram;
    NGramTable t;
    t.cols = c.pleEmbedDim / heads;
    NGramHash &h = t.hash;
    const std::vector<uint64_t> multipliers = loadI64(model, p + "layer_multipliers", c.ngramSize);
    std::copy(multipliers.begin(), multipliers.end(), h.multipliers.begin());
    h.vocabSizes = loadI64(model, p + "ngram_heads_vocab_sizes", heads);
    h.offsets = loadI64(model, p + "ngram_heads_offsets", heads);
    h.eosToken = c.eosToken;
    h.headsPerNgram = c.headsPerNgram;
    for (size_t i = 0; i + 1 < heads; i++) require(h.offsets[i + 1] == h.headEnd(i), "n-gram heads not contiguous");

    // One embedding, or the checkpoint's shards of it joined along rows; or neither.
    const std::string table = p + "ngram_embedding.";
    if (const TensorInfo *w = model.find(table + "weight")) {
        t.shards.push_back(loadMatrix(model, w->name, w->shape.at(0), t.cols));
    } else {
        for (size_t k = 0; const TensorInfo *w = model.find(table + "shard_" + std::to_string(k) + ".weight"); k++)
            t.shards.push_back(loadMatrix(model, w->name, w->shape.at(0), t.cols));
    }
    if (!t.shards.empty()) {
        t.rowsPerShard = t.shards[0].rows;
        for (const Matrix &shard : t.shards) require(shard.rows == t.rowsPerShard, "n-gram shards differ in size");
        require(h.headEnd(heads - 1) <= t.rowsPerShard * t.shards.size(), "n-gram table too small");
    }
    return t;
}

NGramFileInfo ngramNodeRange(const NGramHash &hash, uint32_t cols, DType dtype, int node, int nodes) {
    const size_t heads = hash.heads();
    require(nodes > 0 && heads % nodes == 0 && node >= 0 && node < nodes,
        std::to_string(heads) + " n-gram heads do not split over " + std::to_string(nodes) + " nodes");
    const size_t first = heads / nodes * node, count = heads / nodes;
    return NGramFileInfo{dtype, cols, uint32_t(first), uint32_t(count), hash.offsets[first],
        hash.headEnd(first + count - 1) - hash.offsets[first]};
}

void Qwen4Reference::useNGramFiles(const std::vector<std::string> &paths) {
    const NGramHash &h = ple_.table.hash;
    require(config_.pleLayer >= 0, "the model has no n-gram table");
    std::vector<NGramFile> files;
    std::vector<size_t> fileOfHead(h.heads(), SIZE_MAX);
    for (const std::string &path : paths) {
        NGramFile f(path);
        const NGramFileInfo &i = f.info();
        require(i.cols == ple_.table.cols && i.headCount > 0 && i.firstHead + i.headCount <= h.heads(),
            path + ": does not fit this model's n-gram table");
        require(i.firstRow == h.offsets[i.firstHead] && i.firstRow + i.rowCount == h.headEnd(i.firstHead + i.headCount - 1),
            path + ": its rows are not those of its heads in this model");
        for (size_t k = i.firstHead; k < i.firstHead + i.headCount; k++) {
            require(fileOfHead[k] == SIZE_MAX, path + ": n-gram head " + std::to_string(k) + " is in two files");
            fileOfHead[k] = files.size();
        }
        files.push_back(std::move(f));
    }
    for (size_t k = 0; k < h.heads(); k++)
        require(fileOfHead[k] != SIZE_MAX, "no n-gram file holds head " + std::to_string(k));
    ple_.files = std::move(files);
    ple_.fileOfHead = std::move(fileOfHead);
}

Qwen4Reference::Qwen4Reference(const ModelFile &model, int maxPositions)
    : config_(Qwen4Config::fromJson(model.config())) {
    const Qwen4Config &c = config_;
    maxPositions_ = std::min(maxPositions, c.indexerBudget);
    const size_t d = c.hiddenSize, hc = size_t(c.hcCount) * d, hd = c.headDim;
    embed_ = loadMatrix(model, kPrefix + "embed_tokens.weight", c.vocabSize, d);
    head_ = loadMatrix(model, "lm_head.weight", c.vocabSize, d);
    invFreq_ = ref::invFrequencies(c.ropeTheta, c.rotaryDim / 2, c.rotaryDim);

    const auto loadMixer = [&](const std::string &p, bool inject) {
        Mixer m;
        m.norm = loadOffsetNorm(model, p + "hc_norm.weight", hc);
        m.down = loadMatrix(model, p + "input_mix_weight_down.weight", c.hcLowRank, hc);
        m.up = loadMatrix(model, p + "input_mix_weight_up.weight", hc, c.hcLowRank);
        if (inject) m.inject = loadMatrix(model, p + "block_inject_weight.weight", c.hcCount, hc);
        return m;
    };
    finalMix_ = loadMixer(kPrefix + "hyper_connection_mixer.", false);

    const size_t keyDim = size_t(c.linearKeyHeads) * c.linearKeyDim, valueDim = size_t(c.linearValueHeads) * c.linearValueDim;
    const size_t convChannels = 2 * keyDim + valueDim, ff = c.moeIntermediate, E = c.numExperts;
    for (int i = 0; i < c.numLayers; i++) {
        const std::string p = kPrefix + "layers." + std::to_string(i) + ".";
        Layer l;
        l.full = c.fullAttention[i];
        l.attnMix = loadMixer(p + "attn_hyper_connection.", true);
        l.mlpMix = loadMixer(p + "mlp_hyper_connection.", true);
        if (l.full) {
            const std::string a = p + "self_attn.";
            l.attn.q = loadMatrix(model, a + "q_proj.weight", size_t(c.numHeads) * hd * 2, d);
            l.attn.k = loadMatrix(model, a + "k_proj.weight", size_t(c.numKvHeads) * hd, d);
            l.attn.v = loadMatrix(model, a + "v_proj.weight", size_t(c.numKvHeads) * hd, d);
            l.attn.o = loadMatrix(model, a + "o_proj.weight", d, size_t(c.numHeads) * hd);
            l.attn.qNorm = loadOffsetNorm(model, a + "q_norm.weight", hd);
            l.attn.kNorm = loadOffsetNorm(model, a + "k_norm.weight", hd);
        } else {
            const std::string a = p + "linear_attn.";
            l.delta.qkv = loadMatrix(model, a + "in_proj_qkv.weight", convChannels, d);
            l.delta.z = loadMatrix(model, a + "in_proj_z.weight", valueDim, d);
            l.delta.b = loadMatrix(model, a + "in_proj_b.weight", c.linearValueHeads, d);
            l.delta.a = loadMatrix(model, a + "in_proj_a.weight", c.linearValueHeads, d);
            l.delta.out = loadMatrix(model, a + "out_proj.weight", d, valueDim);
            l.delta.conv = loadVector(model, a + "conv1d.weight", convChannels * c.linearConvKernel);
            l.delta.aLog = loadVector(model, a + "A_log", c.linearValueHeads);
            l.delta.dtBias = loadVector(model, a + "dt_bias", c.linearValueHeads);
            l.delta.norm = loadVector(model, a + "norm.weight", c.linearValueDim); // plain w, not 1 + w
        }
        const std::string m = p + "mlp.";
        l.moe.router = loadMatrix(model, m + "gate.weight", E, d);
        l.moe.sharedGate = loadMatrix(model, m + "shared_expert.gate_proj.weight", c.sharedIntermediate, d);
        l.moe.sharedUp = loadMatrix(model, m + "shared_expert.up_proj.weight", c.sharedIntermediate, d);
        l.moe.sharedDown = loadMatrix(model, m + "shared_expert.down_proj.weight", d, c.sharedIntermediate);
        l.moe.sharedExpertGate = loadMatrix(model, m + "shared_expert_gate.weight", 1, d);
        const bool fused = model.find(m + "experts.gate_up_proj") != nullptr;
        for (size_t e = 0; e < E; e++) {
            if (fused) {
                l.moe.gateUp.push_back(expertMatrix(model, m + "experts.gate_up_proj", e, E, 2 * ff, d));
                l.moe.down.push_back(expertMatrix(model, m + "experts.down_proj", e, E, d, ff));
            } else { // pim-convert --experts-plan: a tensor per expert, each in its own dtype
                const std::string n = m + "experts." + std::to_string(e) + ".";
                l.moe.gateUp.push_back(loadMatrix(model, n + "gate_up_proj", 2 * ff, d));
                l.moe.down.push_back(loadMatrix(model, n + "down_proj", d, ff));
            }
        }
        layers_.push_back(std::move(l));
    }

    if (c.pleLayer >= 0) {
        const std::string p = qwen4PlePrefix(c);
        ple_.table = loadNGramTable(model, c);

        ple_.key = loadMatrix(model, p + "key_proj.weight", hc, c.pleEmbedDim);
        ple_.value = loadMatrix(model, p + "value_proj.weight", d, c.pleEmbedDim);
        ple_.normKey = loadOffsetNorm(model, p + "norm_key.weight", hc);
        ple_.normQuery = loadOffsetNorm(model, p + "norm_query.weight", hc);
        ple_.normConv = loadOffsetNorm(model, p + "norm_conv.weight", hc);
        ple_.conv = loadVector(model, p + "conv1d.weight", hc * c.pleConvKernel);
    }
    reset();
}

void Qwen4Reference::product(const Matrix &w, std::span<const float> x, std::span<float> y) {
    ref::product(w, x, y, useKernels, quantized_);
}

void Qwen4Reference::reset() {
    const Qwen4Config &c = config_;
    position_ = 0;
    const size_t keyDim = size_t(c.linearKeyHeads) * c.linearKeyDim, valueDim = size_t(c.linearValueHeads) * c.linearValueDim;
    for (Layer &l : layers_) {
        l.attn.keys.clear();
        l.attn.values.clear();
        if (!l.full) {
            l.delta.convState.assign(size_t(c.linearConvKernel - 1) * (2 * keyDim + valueDim), 0.0f);
            l.delta.state.assign(size_t(c.linearValueHeads) * c.linearKeyDim * c.linearValueDim, 0.0);
        }
    }
    ple_.convState.assign(size_t(c.pleConvKernel - 1) * c.ngramSize * c.hcCount * c.hiddenSize, 0.0f);
    ple_.history = {-1, -1};
}

void Qwen4Reference::mix(const Mixer &m, const std::vector<float> &h, std::vector<float> &x, float inject[]) const {
    const Qwen4Config &c = config_;
    const size_t d = c.hiddenSize, hc = c.hcCount;
    std::vector<float> hn = h, low(c.hcLowRank), weights(hc * d);
    groupedRmsnorm(hn, m.norm, d, c.normEps);
    ref::matvec(m.down, hn, low);
    for (float &v : low) v = ref::silu(v / float(hc));
    ref::matvec(m.up, low, weights);
    for (size_t j = 0; j < d; j++) {
        double sum = 0;
        for (size_t s = 0; s < hc; s++) sum += double(ref::sigmoid(weights[s * d + j])) * hn[s * d + j];
        x[j] = static_cast<float>(sum / double(hc));
    }
    if (!inject) return;
    std::vector<float> in(hc);
    ref::matvec(m.inject, hn, in);
    for (size_t s = 0; s < hc; s++) inject[s] = 2.0f * ref::sigmoid(in[s] / float(hc));
}

void Qwen4Reference::deltaNet(DeltaNet &l, const std::vector<float> &x, std::vector<float> &out) {
    const Qwen4Config &c = config_;
    const size_t nk = c.linearKeyHeads, nv = c.linearValueHeads, dk = c.linearKeyDim, dv = c.linearValueDim;
    const size_t keyDim = nk * dk, valueDim = nv * dv, channels = 2 * keyDim + valueDim, K = c.linearConvKernel;

    std::vector<float> raw(channels), qkv(channels), z(valueDim), b(nv), a(nv);
    product(l.qkv, x, raw);
    product(l.z, x, z);
    product(l.b, x, b);
    product(l.a, x, a);

    // Causal depthwise conv over the last K inputs (state oldest first), then silu.
    for (size_t ch = 0; ch < channels; ch++) {
        double sum = double(l.conv[ch * K + K - 1]) * raw[ch];
        for (size_t k = 0; k + 1 < K; k++) sum += double(l.conv[ch * K + k]) * l.convState[k * channels + ch];
        qkv[ch] = ref::silu(static_cast<float>(sum));
    }
    std::copy(l.convState.begin() + channels, l.convState.end(), l.convState.begin());
    std::copy(raw.begin(), raw.end(), l.convState.end() - channels);

    float *q = qkv.data(), *k = qkv.data() + keyDim, *v = qkv.data() + 2 * keyDim;
    const float qScale = 1.0f / std::sqrt(float(dk));
    for (size_t h = 0; h < nk; h++) {
        l2normalize(std::span(q + h * dk, dk));
        l2normalize(std::span(k + h * dk, dk));
        for (size_t i = 0; i < dk; i++) q[h * dk + i] *= qScale;
    }

    std::vector<float> o(valueDim);
    std::vector<double> kvMem(dv);
    for (size_t h = 0; h < nv; h++) {
        const float *qh = q + (h / (nv / nk)) * dk, *kh = k + (h / (nv / nk)) * dk, *vh = v + h * dv;
        const float beta = ref::sigmoid(b[h]);
        const float g = -std::exp(l.aLog[h]) * softplus(a[h] + l.dtBias[h]);
        const double decay = std::exp(double(g));
        double *S = l.state.data() + h * dk * dv; // [dk, dv]
        for (size_t i = 0; i < dk * dv; i++) S[i] *= decay;
        std::fill(kvMem.begin(), kvMem.end(), 0.0);
        for (size_t i = 0; i < dk; i++)
            for (size_t j = 0; j < dv; j++) kvMem[j] += S[i * dv + j] * kh[i];
        for (size_t j = 0; j < dv; j++) kvMem[j] = (vh[j] - kvMem[j]) * beta; // the delta
        for (size_t i = 0; i < dk; i++)
            for (size_t j = 0; j < dv; j++) S[i * dv + j] += double(kh[i]) * kvMem[j];
        for (size_t j = 0; j < dv; j++) {
            double sum = 0;
            for (size_t i = 0; i < dk; i++) sum += S[i * dv + j] * qh[i];
            o[h * dv + j] = static_cast<float>(sum);
        }
        // Gated RMSNorm: rmsnorm(o) * w * sigmoid(z)
        std::span<float> oh(o.data() + h * dv, dv);
        ref::rmsnorm(oh, l.norm, c.normEps);
        for (size_t j = 0; j < dv; j++) oh[j] *= ref::sigmoid(z[h * dv + j]);
    }
    product(l.out, o, out);
}

void Qwen4Reference::attention(Attention &l, const std::vector<float> &x, std::vector<float> &out) {
    const Qwen4Config &c = config_;
    const size_t hd = c.headDim, heads = c.numHeads, kvDim = size_t(c.numKvHeads) * hd, group = heads / c.numKvHeads;
    std::vector<float> qg(heads * hd * 2), k(kvDim), v(kvDim);
    product(l.q, x, qg);
    product(l.k, x, k);
    product(l.v, x, v);
    // q_proj gives each head its query then its output gate, [head, 2 * headDim].
    std::vector<float> q(heads * hd), gate(heads * hd);
    for (size_t h = 0; h < heads; h++) {
        std::copy_n(qg.begin() + h * 2 * hd, hd, q.begin() + h * hd);
        std::copy_n(qg.begin() + h * 2 * hd + hd, hd, gate.begin() + h * hd);
        std::span<float> qh(q.data() + h * hd, hd);
        ref::rmsnorm(qh, l.qNorm, c.normEps);
        ref::rope(qh.first(c.rotaryDim), position_, invFreq_);
    }
    for (int h = 0; h < c.numKvHeads; h++) {
        std::span<float> kh(k.data() + h * hd, hd);
        ref::rmsnorm(kh, l.kNorm, c.normEps);
        ref::rope(kh.first(c.rotaryDim), position_, invFreq_);
    }
    l.keys.insert(l.keys.end(), k.begin(), k.end());
    l.values.insert(l.values.end(), v.begin(), v.end());

    const size_t n = size_t(position_) + 1;
    std::vector<float> attended(heads * hd);
    for (size_t h = 0; h < heads; h++) {
        const size_t offset = (h / group) * hd;
        ref::attendHead(q.data() + h * hd, l.keys.data() + offset, l.values.data() + offset, n, kvDim, hd,
            attended.data() + h * hd);
    }
    for (size_t i = 0; i < attended.size(); i++) attended[i] *= ref::sigmoid(gate[i]);
    product(l.o, attended, out);
}

void Qwen4Reference::quantizeExperts(DType gateUp, DType down) {
    quantizeExperts(ExpertPlan::uniform(config_.numLayers, config_.numExperts, gateUp, down));
}

void Qwen4Reference::quantizeExperts(ExpertPlan plan) {
    require(plan.layers == config_.numLayers && plan.experts == config_.numExperts, "the expert plan does not fit this model");
    for (const Layer &l : layers_)
        require(!isQuantized(l.moe.gateUp[0].dtype) && !isQuantized(l.moe.down[0].dtype), "the experts are quantized already");
    expertPlan_ = std::move(plan);
    for (Layer &l : layers_) {
        l.moe.qGateUp.assign(l.moe.gateUp.size(), {});
        l.moe.qDown.assign(l.moe.down.size(), {});
    }
}

// Expert e's matrix as the model computes it: the checkpoint's, or its quantization (made on first use).
Matrix Qwen4Reference::expert(const Moe &l, size_t e, bool down) const {
    const Matrix &src = down ? l.down[e] : l.gateUp[e];
    if (!expertPlan_) return src;
    const auto types = expertPlan_->at(routingLayer_, int(e));
    const DType t = down ? types.second : types.first;
    if (!isQuantized(t)) return src;
    std::vector<uint8_t> &packed = down ? l.qDown[e] : l.qGateUp[e];
    if (packed.empty()) {
        std::vector<float> f32(src.rows * src.cols);
        convertDType(src.data, src.dtype, f32.data(), DType::F32, f32.size());
        packed.resize(quantizedBytes(t, src.rows, src.cols));
        quantizeMatrix(f32.data(), src.rows, src.cols, t, packed.data());
    }
    return Matrix{packed.data(), t, src.rows, src.cols};
}

void Qwen4Reference::moe(const Moe &l, const std::vector<float> &x, std::vector<float> &out) {
    const Qwen4Config &c = config_;
    const size_t d = c.hiddenSize, ff = c.moeIntermediate, sf = c.sharedIntermediate;

    std::vector<float> logits(c.numExperts);
    product(l.router, x, logits);
    const float top = *std::max_element(logits.begin(), logits.end());
    double total = 0;
    std::vector<double> probs(logits.size());
    for (size_t e = 0; e < probs.size(); e++) total += (probs[e] = std::exp(double(logits[e]) - top));
    for (double &p : probs) p /= total;
    std::vector<int> order(c.numExperts);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + c.expertsPerToken, order.end(),
        [&](int a, int b) { return probs[a] > probs[b] || (probs[a] == probs[b] && a < b); });
    double chosen = 0;
    for (int i = 0; i < c.expertsPerToken; i++) chosen += probs[order[i]];
    if (onRoute) {
        std::vector<float> weights(c.expertsPerToken);
        for (int i = 0; i < c.expertsPerToken; i++) weights[i] = float(c.normTopK ? probs[order[i]] / chosen : probs[order[i]]);
        onRoute(routingLayer_, std::span<const int>(order.data(), size_t(c.expertsPerToken)), weights);
    }

    std::vector<double> sum(d, 0.0);
    std::vector<float> gu(2 * ff), act(ff), y(d);
    for (int i = 0; i < c.expertsPerToken; i++) {
        const int e = order[i];
        const double w = c.normTopK ? probs[e] / chosen : probs[e];
        product(expert(l, size_t(e), false), x, gu);
        for (size_t j = 0; j < ff; j++) act[j] = ref::silu(gu[j]) * gu[ff + j];
        product(expert(l, size_t(e), true), act, y);
        for (size_t j = 0; j < d; j++) sum[j] += w * y[j];
    }

    std::vector<float> g(sf), u(sf), s(1);
    product(l.sharedGate, x, g);
    product(l.sharedUp, x, u);
    for (size_t j = 0; j < sf; j++) g[j] = ref::silu(g[j]) * u[j];
    product(l.sharedDown, g, y);
    product(l.sharedExpertGate, x, s);
    const float sharedWeight = ref::sigmoid(s[0]);
    for (size_t j = 0; j < d; j++) out[j] = static_cast<float>(sum[j] + double(sharedWeight * y[j]));
}

void Qwen4Reference::ple(int32_t token, std::vector<float> &h) {
    const Qwen4Config &c = config_;
    const size_t d = c.hiddenSize, hc = size_t(c.hcCount) * d, heads = ple_.table.hash.heads();
    const size_t width = ple_.table.cols, K = c.pleConvKernel, dilation = c.ngramSize;

    const int64_t hist[3] = {token, ple_.history[0], ple_.history[1]};
    std::vector<uint32_t> rows(heads);
    ple_.table.hash.rows(hist, rows.data());
    ple_.history = {token, ple_.history[0]};
    std::vector<float> e(heads * width);
    for (size_t i = 0; i < heads; i++) {
        if (ple_.files.empty()) ple_.table.readRow(rows[i], e.data() + i * width);
        else ple_.files[ple_.fileOfHead[i]].read(rows[i], e.data() + i * width);
    }

    std::vector<float> key(hc), value(d), query = h;
    product(ple_.key, e, key);
    product(ple_.value, e, value);
    groupedRmsnorm(key, ple_.normKey, d, c.normEps);
    groupedRmsnorm(query, ple_.normQuery, d, c.normEps);

    std::vector<float> gated(hc);
    for (int s = 0; s < c.hcCount; s++) {
        double dot = 0;
        for (size_t j = 0; j < d; j++) dot += double(key[s * d + j]) * query[s * d + j];
        float g = static_cast<float>(dot / std::sqrt(double(d)));
        g = g == 0.0f ? 0.0f : std::copysign(std::sqrt(std::max(std::fabs(g), 1e-6f)), g); // signed sqrt
        const float w = ref::sigmoid(g);
        for (size_t j = 0; j < d; j++) gated[s * d + j] = w * value[j];
    }
    std::vector<float> normed = gated;
    groupedRmsnorm(normed, ple_.normConv, d, c.normEps);

    // Dilated causal depthwise conv: tap k reads (K - 1 - k) * dilation positions back. The state holds the
    // last (K - 1) * dilation normed inputs, oldest first.
    const size_t back = (K - 1) * dilation;
    for (size_t ch = 0; ch < hc; ch++) {
        double sum = double(ple_.conv[ch * K + K - 1]) * normed[ch];
        for (size_t k = 0; k + 1 < K; k++) sum += double(ple_.conv[ch * K + k]) * ple_.convState[(k * dilation) * hc + ch];
        h[ch] += gated[ch] + ref::silu(static_cast<float>(sum));
    }
    if (back > 0) {
        std::copy(ple_.convState.begin() + hc, ple_.convState.end(), ple_.convState.begin());
        std::copy(normed.begin(), normed.end(), ple_.convState.end() - hc);
    }
}

std::vector<float> Qwen4Reference::forward(int32_t token, bool computeLogits) {
    const Qwen4Config &c = config_;
    require(token >= 0 && token < c.vocabSize, "token id " + std::to_string(token) + " out of range");
    require(position_ < maxPositions_, "context full (" + std::to_string(maxPositions_) +
        " positions; past indexer_budget the sparse attention is not implemented)");
    const size_t d = c.hiddenSize, hc = c.hcCount;

    std::vector<float> x(d), out(d), h(hc * d);
    ref::readRow(embed_, size_t(token), x);
    for (size_t s = 0; s < hc; s++) std::copy(x.begin(), x.end(), h.begin() + s * d);

    float inject[16];
    require(hc <= 16, "hc_count above 16");
    for (int i = 0; i < c.numLayers; i++) {
        Layer &l = layers_[i];
        if (i == c.pleLayer) ple(token, h);

        mix(l.attnMix, h, x, inject);
        if (l.full) attention(l.attn, x, out);
        else deltaNet(l.delta, x, out);
        for (size_t s = 0; s < hc; s++)
            for (size_t j = 0; j < d; j++) h[s * d + j] += out[j] * inject[s];

        mix(l.mlpMix, h, x, inject);
        routingLayer_ = i;
        moe(l.moe, x, out);
        for (size_t s = 0; s < hc; s++)
            for (size_t j = 0; j < d; j++) h[s * d + j] += out[j] * inject[s];
        if (onLayerOutput) onLayerOutput(i, h);
    }
    position_++;
    if (!computeLogits) return {};

    mix(finalMix_, h, x, nullptr);
    std::vector<float> logits(c.vocabSize);
    product(head_, x, logits);
    return logits;
}

} // namespace pi
