#include "lfm3.hpp"
#include "quant.hpp"
#include "thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace pi {

namespace {

void require(bool ok, const std::string &what) {
    if (!ok) throw std::runtime_error("lfm3: " + what);
}

int intField(const json::Value &config, const char *key) {
    const int64_t v = config[key].asInt();
    require(v > 0 && v < (1 << 30), std::string("bad ") + key);
    return static_cast<int>(v);
}

bool boolField(const json::Value &config, const char *key, bool fallback) {
    const json::Value *v = config.find(key);
    return v ? v->asBool() : fallback;
}

Lfm3Config::Rope ropeFor(const json::Value &config, const char *layerType, int headDim) {
    const json::Value &p = config["rope_parameters"][layerType];
    require(p["rope_type"].asString() == "default", std::string("rope_type of ") + layerType);
    const json::Value *factor = p.find("partial_rotary_factor");
    Lfm3Config::Rope rope;
    rope.theta = static_cast<float>(p["rope_theta"].asNumber());
    // HF: rope_angles = int(partial_rotary_factor * head_dim) // 2
    rope.rotatedPairs = static_cast<int>(static_cast<int64_t>((factor ? factor->asNumber() : 1.0) * headDim) / 2);
    require(rope.theta > 0 && rope.rotatedPairs >= 0 && rope.rotatedPairs <= headDim / 2, "bad rope parameters");
    return rope;
}

// Runs fn(begin, end) over [0, n) split across the shared pool's threads.
template <typename F> void parallelFor(size_t n, F &&fn) { ThreadPool::shared().parallelFor(n, 1, fn); }

// y = W x, W [rows, cols]. Quantized matrices are dequantized a row group at a time.
void matvec(const Matrix &w, std::span<const float> x, std::span<float> y) {
    require(x.size() == w.cols && y.size() == w.rows, "matvec shape");
    const auto dot = [&](const float *row) {
        double sum = 0;
        for (size_t c = 0; c < w.cols; c++) sum += double(row[c]) * double(x[c]);
        return static_cast<float>(sum);
    };
    if (isQuantized(w.dtype)) {
        parallelFor(w.rows / kQuantRows, [&](size_t begin, size_t end) {
            std::vector<float> rows(kQuantRows * w.cols);
            for (size_t g = begin; g < end; g++) {
                dequantizeRowGroup(w.data, w.dtype, w.cols, g, rows.data());
                for (size_t r = 0; r < kQuantRows; r++) y[g * kQuantRows + r] = dot(rows.data() + r * w.cols);
            }
        });
        return;
    }
    const size_t rowBytes = w.cols * dtypeSize(w.dtype);
    parallelFor(w.rows, [&](size_t begin, size_t end) {
        std::vector<float> row(w.cols);
        for (size_t r = begin; r < end; r++) {
            convertDType(w.data + r * rowBytes, w.dtype, row.data(), DType::F32, w.cols);
            y[r] = dot(row.data());
        }
    });
}

// Row `row` of W, widened to f32.
void readRow(const Matrix &w, size_t row, std::span<float> out) {
    if (isQuantized(w.dtype)) dequantizeRow(w.data, w.dtype, w.cols, row, out.data());
    else convertDType(w.data + row * w.cols * dtypeSize(w.dtype), w.dtype, out.data(), DType::F32, w.cols);
}

// HF Lfm3RMSNorm: weight * x / sqrt(mean(x^2) + eps), in f32.
void rmsnorm(std::span<float> x, std::span<const float> weight, float eps) {
    double sumSquares = 0;
    for (float v : x) sumSquares += double(v) * double(v);
    const float scale = static_cast<float>(1.0 / std::sqrt(sumSquares / double(x.size()) + double(eps)));
    for (size_t i = 0; i < x.size(); i++) x[i] = weight[i] * (x[i] * scale);
}

float silu(float x) { return x / (1.0f + std::exp(-x)); }
float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// Rotate-half RoPE: pair (j, j + d/2) rotates by pos * invFreq[j].
void rope(std::span<float> head, int pos, const std::vector<float> &invFreq) {
    const size_t half = head.size() / 2;
    for (size_t j = 0; j < half; j++) {
        if (invFreq[j] == 0.0f) continue; // unrotated tail of partial RoPE (cos 1, sin 0)
        const float angle = static_cast<float>(pos) * invFreq[j]; // HF: float32 product
        const float c = std::cos(angle), s = std::sin(angle);
        const float a = head[j], b = head[j + half];
        head[j] = a * c - b * s;
        head[j + half] = b * c + a * s;
    }
}

// HF compute_default_rope_parameters, in float32 like torch.
std::vector<float> invFrequencies(const Lfm3Config::Rope &rope, int headDim) {
    std::vector<float> f(headDim / 2, 0.0f);
    for (int j = 0; j < rope.rotatedPairs; j++)
        f[j] = 1.0f / std::pow(rope.theta, static_cast<float>(2 * j) / static_cast<float>(headDim));
    return f;
}

} // namespace

Lfm3Config Lfm3Config::fromJson(const json::Value &config) {
    require(config["model_type"].asString() == "lfm3", "model_type is not lfm3");
    Lfm3Config c;
    c.vocabSize = intField(config, "vocab_size");
    c.hiddenSize = intField(config, "hidden_size");
    c.intermediateSize = intField(config, "intermediate_size");
    c.numLayers = intField(config, "num_hidden_layers");
    c.numHeads = intField(config, "num_attention_heads");
    c.numKvHeads = intField(config, "num_key_value_heads");
    const json::Value *headDim = config.find("head_dim");
    c.headDim = headDim && !headDim->isNull() ? intField(config, "head_dim") : c.hiddenSize / c.numHeads;
    c.convKernel = intField(config, "conv_L_cache");
    c.normEps = static_cast<float>(config["norm_eps"].asNumber());
    require(c.numHeads % c.numKvHeads == 0 && c.headDim % 2 == 0, "head layout");
    require(!boolField(config, "conv_bias", false), "conv_bias is not supported");
    require(boolField(config, "use_sandwich_norm", true), "only sandwich norms are supported");
    require(boolField(config, "tie_word_embeddings", true), "only tied embeddings are supported");

    const json::Value::Array &types = config["layer_types"].asArray();
    require(types.size() == size_t(c.numLayers), "layer_types length");
    for (const json::Value &t : types) {
        const std::string &s = t.asString();
        if (s == "conv") c.layerTypes.push_back(Lfm3LayerType::Conv);
        else if (s == "full_attention") c.layerTypes.push_back(Lfm3LayerType::FullAttention);
        else if (s == "sliding_attention") c.layerTypes.push_back(Lfm3LayerType::SlidingAttention);
        else throw std::runtime_error("lfm3: unknown layer type " + s);
    }
    const auto has = [&](Lfm3LayerType t) { return std::count(c.layerTypes.begin(), c.layerTypes.end(), t) > 0; };
    if (has(Lfm3LayerType::FullAttention)) c.fullRope = ropeFor(config, "full_attention", c.headDim);
    if (has(Lfm3LayerType::SlidingAttention)) {
        c.slidingRope = ropeFor(config, "sliding_attention", c.headDim);
        c.slidingWindow = intField(config, "sliding_window");
    }
    return c;
}

Matrix loadMatrix(const ModelFile &model, const std::string &name, size_t rows, size_t cols) {
    const TensorInfo &t = model.tensor(name);
    require(t.shape == std::vector<uint64_t>{rows, cols}, "unexpected shape of " + name);
    return Matrix{model.data(t), t.dtype, rows, cols};
}

std::vector<float> loadVector(const ModelFile &model, const std::string &name, size_t n) {
    const TensorInfo &t = model.tensor(name);
    require(t.numel() == n, "unexpected size of " + name);
    std::vector<float> v(n);
    convertDType(model.data(t), t.dtype, v.data(), DType::F32, n);
    return v;
}

Lfm3Reference::Lfm3Reference(const ModelFile &model, int maxPositions)
    : config_(Lfm3Config::fromJson(model.config())), maxPositions_(maxPositions) {
    const Lfm3Config &c = config_;
    const size_t d = c.hiddenSize, ff = c.intermediateSize;
    const size_t qDim = size_t(c.numHeads) * c.headDim, kvDim = size_t(c.numKvHeads) * c.headDim;
    embed_ = loadMatrix(model, "model.embed_tokens.weight", c.vocabSize, d);
    finalNorm_ = loadVector(model, "model.embedding_norm.weight", d);
    fullInvFreq_ = invFrequencies(c.fullRope, c.headDim);
    slidingInvFreq_ = invFrequencies(c.slidingRope, c.headDim);

    for (int i = 0; i < c.numLayers; i++) {
        const std::string p = "model.layers." + std::to_string(i) + ".";
        Layer l;
        l.type = c.layerTypes[i];
        l.operatorNorm = loadVector(model, p + "operator_norm.weight", d);
        l.postOperatorNorm = loadVector(model, p + "post_operator_norm.weight", d);
        l.ffnNorm = loadVector(model, p + "ffn_norm.weight", d);
        l.postFfnNorm = loadVector(model, p + "post_ffn_norm.weight", d);
        l.w1 = loadMatrix(model, p + "feed_forward.w1.weight", ff, d);
        l.w2 = loadMatrix(model, p + "feed_forward.w2.weight", d, ff);
        l.w3 = loadMatrix(model, p + "feed_forward.w3.weight", ff, d);
        if (l.type == Lfm3LayerType::Conv) {
            l.inProj = loadMatrix(model, p + "conv.in_proj.weight", 3 * d, d);
            l.outProj = loadMatrix(model, p + "conv.out_proj.weight", d, d);
            l.convWeight = loadVector(model, p + "conv.conv.weight", d * c.convKernel); // [d, 1, kernel]
        } else {
            l.qProj = loadMatrix(model, p + "self_attn.q_proj.weight", qDim, d);
            l.kProj = loadMatrix(model, p + "self_attn.k_proj.weight", kvDim, d);
            l.vProj = loadMatrix(model, p + "self_attn.v_proj.weight", kvDim, d);
            l.oProj = loadMatrix(model, p + "self_attn.o_proj.weight", d, qDim);
            l.gateProj = loadMatrix(model, p + "self_attn.gate_proj.weight", c.numHeads, d);
            l.qNorm = loadVector(model, p + "self_attn.q_norm.weight", c.headDim);
            l.kNorm = loadVector(model, p + "self_attn.k_norm.weight", c.headDim);
        }
        layers_.push_back(std::move(l));
    }
    reset();
}

void Lfm3Reference::product(const Matrix &w, std::span<const float> x, std::span<float> y) {
    if (!useKernels || !isQuantized(w.dtype)) {
        matvec(w, x, y);
        return;
    }
    require(x.size() == w.cols && y.size() == w.rows, "matvec shape");
    quantizeActivations(x, quantized_);
    const Product p{&w, y.data()};
    pi::matvec(ThreadPool::shared(), std::span(&p, 1), quantized_);
}

void Lfm3Reference::reset() {
    position_ = 0;
    for (Layer &l : layers_) {
        l.convState.assign(l.type == Lfm3LayerType::Conv ? size_t(config_.convKernel - 1) * config_.hiddenSize : 0, 0.0f);
        l.keys.clear();
        l.values.clear();
    }
}

void Lfm3Reference::conv(Layer &l, const std::vector<float> &h, std::vector<float> &out) {
    const size_t d = config_.hiddenSize, k = config_.convKernel;
    std::vector<float> bcx(3 * d);
    product(l.inProj, h, bcx);
    // in_proj output chunks along channels, in this order: B, C, x
    const float *b = bcx.data(), *gate = bcx.data() + d, *x = bcx.data() + 2 * d;

    std::vector<float> bx(d), y(d);
    for (size_t i = 0; i < d; i++) bx[i] = b[i] * x[i];
    for (size_t i = 0; i < d; i++) {
        // window: k - 1 previous inputs (oldest first), then the current one
        double sum = 0;
        for (size_t t = 0; t + 1 < k; t++) sum += double(l.convWeight[i * k + t]) * double(l.convState[t * d + i]);
        sum += double(l.convWeight[i * k + k - 1]) * double(bx[i]);
        y[i] = gate[i] * static_cast<float>(sum);
    }
    // shift the window
    std::copy(l.convState.begin() + d, l.convState.end(), l.convState.begin());
    std::copy(bx.begin(), bx.end(), l.convState.end() - d);
    product(l.outProj, y, out);
}

void Lfm3Reference::attention(Layer &l, const std::vector<float> &h, std::vector<float> &out) {
    const Lfm3Config &c = config_;
    const size_t hd = c.headDim, kvDim = size_t(c.numKvHeads) * hd, group = c.numHeads / c.numKvHeads;
    const bool sliding = l.type == Lfm3LayerType::SlidingAttention;
    const std::vector<float> &invFreq = sliding ? slidingInvFreq_ : fullInvFreq_;

    std::vector<float> q(size_t(c.numHeads) * hd), k(kvDim), v(kvDim), gate(c.numHeads);
    product(l.qProj, h, q);
    product(l.kProj, h, k);
    product(l.vProj, h, v);
    product(l.gateProj, h, gate);
    for (int head = 0; head < c.numHeads; head++) {
        std::span<float> qh(q.data() + head * hd, hd);
        rmsnorm(qh, l.qNorm, c.normEps);
        rope(qh, position_, invFreq);
    }
    for (int head = 0; head < c.numKvHeads; head++) {
        std::span<float> kh(k.data() + head * hd, hd);
        rmsnorm(kh, l.kNorm, c.normEps);
        rope(kh, position_, invFreq);
    }
    l.keys.insert(l.keys.end(), k.begin(), k.end());
    l.values.insert(l.values.end(), v.begin(), v.end());

    const int first = sliding ? std::max(0, position_ - c.slidingWindow + 1) : 0;
    const size_t n = size_t(position_ - first + 1);
    const double scale = 1.0 / std::sqrt(double(hd));
    std::vector<float> attended(size_t(c.numHeads) * hd);
    std::vector<double> scores(n);
    for (int head = 0; head < c.numHeads; head++) {
        const size_t kvHead = head / group;
        const float *qh = q.data() + head * hd;
        double maxScore = -INFINITY;
        for (size_t t = 0; t < n; t++) {
            const float *kt = l.keys.data() + (first + t) * kvDim + kvHead * hd;
            double dot = 0;
            for (size_t j = 0; j < hd; j++) dot += double(qh[j]) * double(kt[j]);
            scores[t] = dot * scale;
            maxScore = std::max(maxScore, scores[t]);
        }
        double total = 0;
        for (double &s : scores) total += (s = std::exp(s - maxScore));
        const float g = sigmoid(gate[head]);
        for (size_t j = 0; j < hd; j++) {
            double sum = 0;
            for (size_t t = 0; t < n; t++) sum += scores[t] * double(l.values[(first + t) * kvDim + kvHead * hd + j]);
            attended[head * hd + j] = static_cast<float>(sum / total) * g;
        }
    }
    product(l.oProj, attended, out);
}

std::vector<float> Lfm3Reference::forward(int32_t token, bool computeLogits) {
    const Lfm3Config &c = config_;
    require(token >= 0 && token < c.vocabSize, "token id " + std::to_string(token) + " out of range");
    require(position_ < maxPositions_, "context full (" + std::to_string(maxPositions_) + " positions)");
    const size_t d = c.hiddenSize;

    std::vector<float> x(d), h(d), out(d), gate(c.intermediateSize), up(c.intermediateSize);
    readRow(embed_, size_t(token), x);

    for (int i = 0; i < c.numLayers; i++) {
        Layer &l = layers_[i];
        h = x;
        rmsnorm(h, l.operatorNorm, c.normEps);
        if (l.type == Lfm3LayerType::Conv) conv(l, h, out);
        else attention(l, h, out);
        rmsnorm(out, l.postOperatorNorm, c.normEps);
        for (size_t j = 0; j < d; j++) x[j] += out[j];

        h = x;
        rmsnorm(h, l.ffnNorm, c.normEps);
        product(l.w1, h, gate);
        product(l.w3, h, up);
        for (size_t j = 0; j < gate.size(); j++) gate[j] = silu(gate[j]) * up[j];
        product(l.w2, gate, out);
        rmsnorm(out, l.postFfnNorm, c.normEps);
        for (size_t j = 0; j < d; j++) x[j] += out[j];
        if (onLayerOutput) onLayerOutput(i, x);
    }
    position_++;
    if (!computeLogits) return {};

    rmsnorm(x, finalNorm_, c.normEps);
    std::vector<float> logits(c.vocabSize);
    product(embed_, x, logits);
    return logits;
}

} // namespace pi
