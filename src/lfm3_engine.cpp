#include "lfm3_engine.hpp"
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

float dot(const float *a, const float *b, size_t n) {
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

// q · k with k in f16; n a multiple of 8.
float dotF16(const float *q, const uint16_t *k, size_t n) {
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0;
    for (size_t i = 0; i < n; i += 8) {
        const float16x8_t kk = vld1q_f16(reinterpret_cast<const float16_t *>(k + i));
        s0 = vfmaq_f32(s0, vld1q_f32(q + i), vcvt_f32_f16(vget_low_f16(kk)));
        s1 = vfmaq_f32(s1, vld1q_f32(q + i + 4), vcvt_high_f32_f16(kk));
    }
    return vaddvq_f32(vaddq_f32(s0, s1));
}

// out += p * v, v in f16; n a multiple of 8.
void axpyF16(float *out, float p, const uint16_t *v, size_t n) {
    for (size_t i = 0; i < n; i += 8) {
        const float16x8_t vv = vld1q_f16(reinterpret_cast<const float16_t *>(v + i));
        vst1q_f32(out + i, vfmaq_n_f32(vld1q_f32(out + i), vcvt_f32_f16(vget_low_f16(vv)), p));
        vst1q_f32(out + i + 4, vfmaq_n_f32(vld1q_f32(out + i + 4), vcvt_high_f32_f16(vv), p));
    }
}

void toF16(const float *in, uint16_t *out, size_t n) {
    for (size_t i = 0; i < n; i += 8) {
        const float16x8_t h = vcombine_f16(vcvt_f16_f32(vld1q_f32(in + i)), vcvt_f16_f32(vld1q_f32(in + i + 4)));
        vst1q_f16(reinterpret_cast<float16_t *>(out + i), h);
    }
}

// HF Lfm3RMSNorm: weight * x / sqrt(mean(x^2) + eps).
void rmsnorm(float *x, const float *weight, size_t n, float eps) {
    const float scale = 1.0f / std::sqrt(dot(x, x, n) / float(n) + eps);
    const float32x4_t s = vdupq_n_f32(scale);
    for (size_t i = 0; i < n; i += 4) vst1q_f32(x + i, vmulq_f32(vld1q_f32(weight + i), vmulq_f32(vld1q_f32(x + i), s)));
}

void add(float *x, const float *y, size_t n) {
    for (size_t i = 0; i < n; i += 4) vst1q_f32(x + i, vaddq_f32(vld1q_f32(x + i), vld1q_f32(y + i)));
}

float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// Rotate-half RoPE with precomputed cos / sin per pair (1 and 0 past the rotated pairs).
void rope(float *head, const float *cos, const float *sin, size_t headDim) {
    const size_t half = headDim / 2;
    for (size_t j = 0; j < half; j += 4) {
        const float32x4_t a = vld1q_f32(head + j), b = vld1q_f32(head + j + half);
        const float32x4_t c = vld1q_f32(cos + j), s = vld1q_f32(sin + j);
        vst1q_f32(head + j, vfmsq_f32(vmulq_f32(a, c), b, s));
        vst1q_f32(head + j + half, vfmaq_f32(vmulq_f32(b, c), a, s));
    }
}

void ropeTables(int pos, const std::vector<float> &invFreq, float *cos, float *sin) {
    for (size_t j = 0; j < invFreq.size(); j++) {
        const float angle = static_cast<float>(pos) * invFreq[j]; // HF: float32 product
        cos[j] = invFreq[j] == 0.0f ? 1.0f : std::cos(angle);
        sin[j] = invFreq[j] == 0.0f ? 0.0f : std::sin(angle);
    }
}

std::vector<float> invFrequencies(const Lfm3Config::Rope &rope, int headDim) {
    std::vector<float> f(headDim / 2, 0.0f);
    for (int j = 0; j < rope.rotatedPairs; j++)
        f[j] = 1.0f / std::pow(rope.theta, static_cast<float>(2 * j) / static_cast<float>(headDim));
    return f;
}

Matrix quantizedMatrix(const ModelFile &model, const std::string &name, size_t rows, size_t cols) {
    const Matrix m = loadMatrix(model, name, rows, cols);
    require(isQuantized(m.dtype), name + " is " + dtypeName(m.dtype) + ": convert the model with --dtype q4 or q8");
    return m;
}

} // namespace

Lfm3Engine::Lfm3Engine(const ModelFile &model, Options options)
    : config_(Lfm3Config::fromJson(model.config())), options_(options),
      pool_(std::max(options.threads, options.prefillThreads)) {
    const Lfm3Config &c = config_;
    const size_t d = c.hiddenSize, ff = c.intermediateSize, hd = c.headDim;
    const size_t qDim = size_t(c.numHeads) * hd, kvDim = size_t(c.numKvHeads) * hd;
    require(options_.maxContext > 0 && options_.batch > 0 && options_.threads > 0 && options_.prefillThreads > 0,
        "maxContext, batch and thread counts must be positive");
    require(d % 32 == 0 && ff % 32 == 0 && qDim % 32 == 0 && hd % 8 == 0, "unsupported dimensions");

    embed_ = quantizedMatrix(model, "model.embed_tokens.weight", c.vocabSize, d);
    finalNorm_ = loadVector(model, "model.embedding_norm.weight", d);
    fullInvFreq_ = invFrequencies(c.fullRope, c.headDim);
    slidingInvFreq_ = invFrequencies(c.slidingRope, c.headDim);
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
    headGate_.resize(b * c.numHeads);
    scores_.resize(size_t(c.numHeads) * options_.maxContext);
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

size_t Lfm3Engine::kvBytesPerPosition() const {
    size_t n = 0;
    for (const Layer &l : layers_) n += l.type == Lfm3LayerType::FullAttention;
    return n * 2 * size_t(config_.numKvHeads) * config_.headDim * sizeof(uint16_t);
}

size_t Lfm3Engine::slidingKvBytes() const {
    size_t bytes = 0;
    for (const Layer &l : layers_)
        if (l.type == Lfm3LayerType::SlidingAttention)
            bytes += size_t(l.slots) * 2 * config_.numKvHeads * config_.headDim * sizeof(uint16_t);
    return bytes;
}

void Lfm3Engine::products(std::initializer_list<Product> list, const float *input, size_t n) {
    const std::span<const Product> span(list.begin(), list.size());
    const size_t cols = list.begin()->w->cols;
    if (n == 1) {
        quantizeActivations(std::span(input, cols), quantized_);
        matvec(pool_, span, quantized_, options_.threads);
    } else {
        quantizeActivations(pool_, std::span(input, n * cols), n, quantized_);
        matmul(pool_, span, quantized_, options_.prefillThreads);
    }
}

void Lfm3Engine::rmsnorms(float *x, const std::vector<float> &weight, size_t n) {
    for (size_t t = 0; t < n; t++) rmsnorm(x + t * weight.size(), weight.data(), weight.size(), config_.normEps);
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
    pool_.parallelFor(
        c.numHeads, 1,
        [&](size_t begin, size_t end) {
            for (size_t head = begin; head < end; head++) {
                const size_t kvHead = head / group;
                float *scores = scores_.data() + head * options_.maxContext;
                for (size_t t = 0; t < n; t++) {
                    const size_t pos = size_t(position_) + t;
                    const float *hIn = h_.data() + t * d;
                    const float gate = sigmoid(dot(l.gateProj.data() + head * d, hIn, d));
                    float *qh = q_.data() + t * qDim + head * hd;
                    rmsnorm(qh, l.qNorm.data(), hd, c.normEps);
                    rope(qh, cos + t * half, sin + t * half, hd);
                    // positions first..pos; position p is in slot p % slots
                    const size_t first = sliding && pos + 1 > size_t(c.slidingWindow) ? pos + 1 - c.slidingWindow : 0;
                    const size_t count = pos + 1 - first;
                    float maxScore = -INFINITY;
                    for (size_t i = 0; i < count; i++) {
                        const size_t slot = (first + i) % size_t(l.slots);
                        scores[i] = dotF16(qh, l.keys.get() + slot * kvDim + kvHead * hd, hd) * scale;
                        maxScore = std::max(maxScore, scores[i]);
                    }
                    float total = 0;
                    for (size_t i = 0; i < count; i++) total += (scores[i] = std::exp(scores[i] - maxScore));
                    float *out = attended_.data() + t * qDim + head * hd;
                    std::fill(out, out + hd, 0.0f);
                    for (size_t i = 0; i < count; i++) {
                        const size_t slot = (first + i) % size_t(l.slots);
                        axpyF16(out, scores[i], l.values.get() + slot * kvDim + kvHead * hd, hd);
                    }
                    const float g = gate / total;
                    for (size_t j = 0; j < hd; j++) out[j] *= g;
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
        rmsnorms(h_.data(), l.operatorNorm, n);
        if (l.type == Lfm3LayerType::Conv) conv(l, n);
        else attention(l, n);
        rmsnorms(out_.data(), l.postOperatorNorm, n);
        add(x_.data(), out_.data(), n * d);

        std::copy(x_.begin(), x_.begin() + n * d, h_.begin());
        rmsnorms(h_.data(), l.ffnNorm, n);
        products({{&l.w1, gate_.data()}, {&l.w3, up_.data()}}, h_.data(), n);
        // silu(w1 h) * w3 h
        const auto glu = [&](size_t begin, size_t end) {
            for (size_t j = begin; j < end; j++) gate_[j] = gate_[j] / (1.0f + std::exp(-gate_[j])) * up_[j];
        };
        if (n == 1) glu(0, ff);
        else pool_.parallelFor(n * ff, ff, glu, options_.prefillThreads);
        products({{&l.w2, out_.data()}}, gate_.data(), n);
        rmsnorms(out_.data(), l.postFfnNorm, n);
        add(x_.data(), out_.data(), n * d);
    }
    position_ += int(n);
    if (logits == Logits::None) return {};

    // the head: for the last token, or for all of them
    const size_t first = logits == Logits::Last ? n - 1 : 0, rows = n - first;
    float *hidden = x_.data() + first * d;
    rmsnorms(hidden, finalNorm_, rows);
    logits_.resize(rows * size_t(c.vocabSize));
    products({{&embed_, logits_.data()}}, hidden, rows);
    return logits_;
}

std::span<const float> Lfm3Engine::decode(int32_t token, bool computeLogits) {
    return forward(std::span(&token, 1), computeLogits ? Logits::Last : Logits::None);
}

std::span<const float> Lfm3Engine::prefill(std::span<const int32_t> tokens, bool computeLogits) {
    std::span<const float> logits;
    for (size_t i = 0; i < tokens.size(); i += size_t(options_.batch)) {
        const size_t n = std::min(tokens.size() - i, size_t(options_.batch));
        const bool last = i + n == tokens.size();
        logits = forward(tokens.subspan(i, n), last && computeLogits ? Logits::Last : Logits::None);
    }
    return logits;
}

std::span<const float> Lfm3Engine::evaluate(std::span<const int32_t> tokens) { return forward(tokens, Logits::All); }

} // namespace pi
