#include "lfm3_engine.hpp"
#include "engine_ops.hpp"
#include "quant.hpp"

#include <arm_neon.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace pi {

namespace {

void require(bool ok, const std::string &what) {
    if (!ok) throw std::runtime_error("lfm3 engine: " + what);
}

float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// KV cache bytes per position: the full-attention layers' f16 keys and values.
size_t fullKvBytes(const Lfm3Config &c) {
    size_t n = 0;
    for (Lfm3LayerType t : c.layerTypes) n += t == Lfm3LayerType::FullAttention;
    return n * 2 * size_t(c.numKvHeads) * c.headDim * sizeof(uint16_t);
}

} // namespace

using namespace ops;

Lfm3Engine::Lfm3Engine(const ModelFile &model, Options options)
    : Lfm3Engine(model, options, Lfm3Config::fromJson(model.config())) {}

Lfm3Engine::Lfm3Engine(const ModelFile &model, Options options, Lfm3Config config)
    : Engine(model, options, fullKvBytes(config)), config_(std::move(config)) {
    const Lfm3Config &c = config_;
    const size_t d = c.hiddenSize, ff = c.intermediateSize, hd = c.headDim;
    const size_t qDim = size_t(c.numHeads) * hd, kvDim = size_t(c.numKvHeads) * hd;
    require(d % 32 == 0 && ff % 32 == 0 && qDim % 32 == 0 && hd % 16 == 0 &&
        c.numHeads / c.numKvHeads <= 64, "unsupported dimensions");

    embed_ = quantizedMatrix(model, "model.embed_tokens.weight", c.vocabSize, d);
    finalNorm_ = loadVector(model, "model.embedding_norm.weight", d);
    fullInvFreq_ = invFrequencies(c.fullRope.theta, c.fullRope.rotatedPairs, c.headDim);
    slidingInvFreq_ = invFrequencies(c.slidingRope.theta, c.slidingRope.rotatedPairs, c.headDim);
    const size_t k = c.convKernel;

    for (int i = 0; i < c.numLayers; i++) {
        const std::string p = "model.layers." + std::to_string(i) + ".";
        Layer l;
        l.type = c.layerTypes[i];
        l.operatorNorm = loadVector(model, p + "operator_norm.weight", d);
        l.postOperatorNorm = loadVector(model, p + "post_operator_norm.weight", d);
        l.ffnNorm = loadVector(model, p + "ffn_norm.weight", d);
        l.postFfnNorm = loadVector(model, p + "post_ffn_norm.weight", d);
        l.w1 = quantizedMatrix(model, p + "feed_forward.w1.weight", ff, d);
        l.w2 = quantizedMatrix(model, p + "feed_forward.w2.weight", d, ff);
        l.w3 = quantizedMatrix(model, p + "feed_forward.w3.weight", ff, d);
        if (l.type == Lfm3LayerType::Conv) {
            l.inProj = quantizedMatrix(model, p + "conv.in_proj.weight", 3 * d, d);
            l.outProj = quantizedMatrix(model, p + "conv.out_proj.weight", d, d);
            const std::vector<float> w = loadVector(model, p + "conv.conv.weight", d * k); // [d, 1, kernel]
            l.convWeight.resize(k * d);
            for (size_t ch = 0; ch < d; ch++)
                for (size_t t = 0; t < k; t++) l.convWeight[t * d + ch] = w[ch * k + t];
        } else {
            l.qProj = quantizedMatrix(model, p + "self_attn.q_proj.weight", qDim, d);
            l.kProj = quantizedMatrix(model, p + "self_attn.k_proj.weight", kvDim, d);
            l.vProj = quantizedMatrix(model, p + "self_attn.v_proj.weight", kvDim, d);
            l.oProj = quantizedMatrix(model, p + "self_attn.o_proj.weight", d, qDim);
            l.gateProj = loadVector(model, p + "self_attn.gate_proj.weight", size_t(c.numHeads) * d);
            l.qNorm = loadVector(model, p + "self_attn.q_norm.weight", hd);
            l.kNorm = loadVector(model, p + "self_attn.k_norm.weight", hd);
            l.slots = l.type == Lfm3LayerType::SlidingAttention
                ? std::min(c.slidingWindow + options_.batch - 1, options_.maxContext)
                : options_.maxContext;
            // not value-initialized: pages are only touched as positions are written
            l.keys.reset(new uint16_t[size_t(l.slots) * kvDim]);
            l.values.reset(new uint16_t[size_t(l.slots) * kvDim]);
        }
        layers_.push_back(std::move(l));
    }

    const size_t b = options_.batch;
    x_.resize(b * d), h_.resize(b * d), out_.resize(b * d), bcx_.resize(b * 3 * d), y_.resize(b * d);
    gate_.resize(b * ff), up_.resize(b * ff);
    q_.resize(b * qDim), k_.resize(b * kvDim), v_.resize(b * kvDim), attended_.resize(b * qDim);
    scores_.resize(size_t(c.numKvHeads) * 4 * options_.maxContext);
    fullCos_.resize(b * hd / 2), fullSin_.resize(b * hd / 2), slidingCos_.resize(b * hd / 2), slidingSin_.resize(b * hd / 2);
    reset();
}

void Lfm3Engine::reset() {
    position_ = 0;
    for (Layer &l : layers_)
        if (l.type == Lfm3LayerType::Conv) l.convState.assign(size_t(config_.convKernel - 1) * config_.hiddenSize, 0.0f);
}

Lfm3Engine::Checkpoint Lfm3Engine::checkpoint() const {
    Checkpoint c;
    c.position = position_;
    const size_t kvDim = size_t(config_.numKvHeads) * config_.headDim;
    for (const Layer &l : layers_) {
        if (l.type == Lfm3LayerType::Conv) c.conv.push_back(l.convState);
        if (l.type != Lfm3LayerType::SlidingAttention) continue;
        // the slots written so far
        const size_t used = std::min(size_t(position_), size_t(l.slots)) * kvDim;
        c.keys.emplace_back(l.keys.get(), l.keys.get() + used);
        c.values.emplace_back(l.values.get(), l.values.get() + used);
    }
    return c;
}

void Lfm3Engine::restore(const Checkpoint &c) {
    require(c.position >= 0 && c.position <= position_, "checkpoint is ahead of the sequence");
    size_t conv = 0, sliding = 0;
    for (Layer &l : layers_) {
        if (l.type == Lfm3LayerType::Conv) l.convState = c.conv.at(conv++);
        if (l.type != Lfm3LayerType::SlidingAttention) continue;
        std::copy(c.keys.at(sliding).begin(), c.keys.at(sliding).end(), l.keys.get());
        std::copy(c.values.at(sliding).begin(), c.values.at(sliding).end(), l.values.get());
        sliding++;
    }
    position_ = c.position;
}

size_t Lfm3Engine::kvBytesPerPosition() const { return fullKvBytes(config_); }

size_t Lfm3Engine::slidingKvBytes() const {
    size_t bytes = 0;
    for (const Layer &l : layers_)
        if (l.type == Lfm3LayerType::SlidingAttention)
            bytes += size_t(l.slots) * 2 * config_.numKvHeads * config_.headDim * sizeof(uint16_t);
    return bytes;
}

void Lfm3Engine::conv(Layer &l, size_t n) {
    const size_t d = config_.hiddenSize, window = config_.convKernel - 1;
    products({{&l.inProj, bcx_.data()}}, h_.data(), n);
    // token by token: each one's window holds the inputs of the ones before it
    for (size_t t = 0; t < n; t++) {
        const size_t pos = size_t(position_) + t;
        // in_proj output chunks along channels, in this order: B, C, x
        const float *b = bcx_.data() + t * 3 * d, *c = b + d, *x = b + 2 * d;
        float *current = l.convState.data() + (pos % window) * d; // the oldest input, replaced below
        float *y = y_.data() + t * d;
        for (size_t i = 0; i < d; i += 4) {
            const float32x4_t bx = vmulq_f32(vld1q_f32(b + i), vld1q_f32(x + i));
            // the window, oldest first: inputs of positions pos - window .. pos - 1, then pos
            float32x4_t acc = vmulq_f32(vld1q_f32(l.convWeight.data() + window * d + i), bx);
            for (size_t k = 0; k < window; k++) {
                const float *state = l.convState.data() + ((pos + k) % window) * d;
                acc = vfmaq_f32(acc, vld1q_f32(l.convWeight.data() + k * d + i), vld1q_f32(state + i));
            }
            vst1q_f32(y + i, vmulq_f32(vld1q_f32(c + i), acc));
            vst1q_f32(current + i, bx);
        }
    }
    products({{&l.outProj, out_.data()}}, y_.data(), n);
}

void Lfm3Engine::attention(Layer &l, size_t n) {
    const Lfm3Config &c = config_;
    const size_t d = c.hiddenSize, hd = c.headDim, half = hd / 2;
    const size_t qDim = size_t(c.numHeads) * hd, kvDim = size_t(c.numKvHeads) * hd;
    const size_t group = c.numHeads / c.numKvHeads;
    const bool sliding = l.type == Lfm3LayerType::SlidingAttention;
    const float *cos = sliding ? slidingCos_.data() : fullCos_.data();
    const float *sin = sliding ? slidingSin_.data() : fullSin_.data();

    products({{&l.qProj, q_.data()}, {&l.kProj, k_.data()}, {&l.vProj, v_.data()}}, h_.data(), n);
    require(sliding || size_t(position_) + n <= size_t(l.slots), "context full (" + std::to_string(l.slots) + " positions)");
    // keys and values of the whole batch first: every token attends to the ones before it
    for (size_t t = 0; t < n; t++) {
        float *k = k_.data() + t * kvDim;
        for (int head = 0; head < c.numKvHeads; head++) {
            rmsnorm(k + head * hd, l.kNorm.data(), hd, c.normEps);
            rope(k + head * hd, cos + t * half, sin + t * half, hd);
        }
        const size_t slot = (size_t(position_) + t) % size_t(l.slots);
        toF16(k, l.keys.get() + slot * kvDim, kvDim);
        toF16(v_.data() + t * kvDim, l.values.get() + slot * kvDim, kvDim);
    }

    const float scale = 1.0f / std::sqrt(float(hd));
    // a KV head and the query heads that share it, per task: its keys and values are read once for all of them
    pool_.parallelFor(
        c.numKvHeads, 1,
        [&](size_t begin, size_t end) {
            for (size_t kvHead = begin; kvHead < end; kvHead++) {
                float *scores = scores_.data() + kvHead * 4 * options_.maxContext;
                float totals[64];
                for (size_t t = 0; t < n; t++) {
                    const size_t pos = size_t(position_) + t;
                    const float *hIn = h_.data() + t * d;
                    float *q = q_.data() + t * qDim + kvHead * group * hd;
                    for (size_t g = 0; g < group; g++) {
                        rmsnorm(q + g * hd, l.qNorm.data(), hd, c.normEps);
                        rope(q + g * hd, cos + t * half, sin + t * half, hd);
                    }
                    // positions first..pos; position p is in slot p % slots
                    const size_t first = sliding && pos + 1 > size_t(c.slidingWindow) ? pos + 1 - c.slidingWindow : 0;
                    float *out = attended_.data() + t * qDim + kvHead * group * hd;
                    attendF16(q, group, l.keys.get() + kvHead * hd, l.values.get() + kvHead * hd, first,
                        pos + 1 - first, size_t(l.slots), kvDim, hd, scale, scores, out, totals);
                    for (size_t g = 0; g < group; g++) {
                        const size_t head = kvHead * group + g;
                        const float gate = sigmoid(dot(l.gateProj.data() + head * d, hIn, d)) / totals[g];
                        for (size_t j = 0; j < hd; j++) out[g * hd + j] *= gate;
                    }
                }
            }
        },
        threadsFor(n));
    products({{&l.oProj, out_.data()}}, attended_.data(), n);
}

std::span<const float> Lfm3Engine::forward(std::span<const int32_t> tokens, Logits logits) {
    const Lfm3Config &c = config_;
    const size_t n = tokens.size(), d = c.hiddenSize, ff = c.intermediateSize, half = c.headDim / 2;
    require(n > 0 && n <= size_t(options_.batch), "batch of " + std::to_string(n) + " tokens");
    for (size_t t = 0; t < n; t++) {
        require(tokens[t] >= 0 && tokens[t] < c.vocabSize, "token id " + std::to_string(tokens[t]) + " out of range");
        dequantizeRow(embed_.data, embed_.dtype, d, size_t(tokens[t]), x_.data() + t * d);
        ropeTables(position_ + int(t), fullInvFreq_, fullCos_.data() + t * half, fullSin_.data() + t * half);
        ropeTables(position_ + int(t), slidingInvFreq_, slidingCos_.data() + t * half, slidingSin_.data() + t * half);
    }

    for (Layer &l : layers_) {
        std::copy(x_.begin(), x_.begin() + n * d, h_.begin());
        rmsnorms(h_.data(), l.operatorNorm, n, c.normEps);
        if (l.type == Lfm3LayerType::Conv) conv(l, n);
        else attention(l, n);
        rmsnorms(out_.data(), l.postOperatorNorm, n, c.normEps);
        add(x_.data(), out_.data(), n * d);

        std::copy(x_.begin(), x_.begin() + n * d, h_.begin());
        rmsnorms(h_.data(), l.ffnNorm, n, c.normEps);
        products({{&l.w1, gate_.data()}, {&l.w3, up_.data()}}, h_.data(), n);
        swiglu(gate_.data(), up_.data(), n, ff); // silu(w1 h) * w3 h
        products({{&l.w2, out_.data()}}, gate_.data(), n);
        rmsnorms(out_.data(), l.postFfnNorm, n, c.normEps);
        add(x_.data(), out_.data(), n * d);
    }
    position_ += int(n);
    if (logits == Logits::None) return {};

    // the head: for the last token, or for all of them
    const size_t first = logits == Logits::Last ? n - 1 : 0, rows = n - first;
    float *hidden = x_.data() + first * d;
    rmsnorms(hidden, finalNorm_, rows, c.normEps);
    logits_.resize(rows * size_t(c.vocabSize));
    products({{&embed_, logits_.data()}}, hidden, rows);
    return logits_;
}

} // namespace pi
