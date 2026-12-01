#include "engine_ops.hpp"
#include "model.hpp"
#include "quant.hpp"

#include <arm_neon.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace pi::ops {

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

float dotF16(const float *q, const uint16_t *k, size_t n) {
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0;
    for (size_t i = 0; i < n; i += 8) {
        const float16x8_t kk = vld1q_f16(reinterpret_cast<const float16_t *>(k + i));
        s0 = vfmaq_f32(s0, vld1q_f32(q + i), vcvt_f32_f16(vget_low_f16(kk)));
        s1 = vfmaq_f32(s1, vld1q_f32(q + i + 4), vcvt_high_f32_f16(kk));
    }
    return vaddvq_f32(vaddq_f32(s0, s1));
}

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

void add(float *x, const float *y, size_t n) {
    for (size_t i = 0; i < n; i += 4) vst1q_f32(x + i, vaddq_f32(vld1q_f32(x + i), vld1q_f32(y + i)));
}

void rmsnorm(float *x, const float *weight, size_t n, float eps) {
    const float scale = 1.0f / std::sqrt(dot(x, x, n) / float(n) + eps);
    const float32x4_t s = vdupq_n_f32(scale);
    for (size_t i = 0; i < n; i += 4) vst1q_f32(x + i, vmulq_f32(vld1q_f32(weight + i), vmulq_f32(vld1q_f32(x + i), s)));
}

std::vector<float> invFrequencies(float theta, int rotatedPairs, int headDim) {
    std::vector<float> f(headDim / 2, 0.0f);
    for (int j = 0; j < rotatedPairs; j++)
        f[j] = 1.0f / std::pow(theta, static_cast<float>(2 * j) / static_cast<float>(headDim));
    return f;
}

void ropeTables(int pos, const std::vector<float> &invFreq, float *cos, float *sin) {
    for (size_t j = 0; j < invFreq.size(); j++) {
        const float angle = static_cast<float>(pos) * invFreq[j]; // HF: float32 product
        cos[j] = invFreq[j] == 0.0f ? 1.0f : std::cos(angle);
        sin[j] = invFreq[j] == 0.0f ? 0.0f : std::sin(angle);
    }
}

void rope(float *head, const float *cos, const float *sin, size_t headDim) {
    const size_t half = headDim / 2;
    for (size_t j = 0; j < half; j += 4) {
        const float32x4_t a = vld1q_f32(head + j), b = vld1q_f32(head + j + half);
        const float32x4_t c = vld1q_f32(cos + j), s = vld1q_f32(sin + j);
        vst1q_f32(head + j, vfmsq_f32(vmulq_f32(a, c), b, s));
        vst1q_f32(head + j + half, vfmaq_f32(vmulq_f32(b, c), a, s));
    }
}

float attendF16(const float *q, const uint16_t *keys, const uint16_t *values, size_t first, size_t count,
    size_t slots, size_t stride, size_t headDim, float scale, float *scores, float *out) {
    float maxScore = -INFINITY;
    for (size_t i = 0; i < count; i++) {
        const size_t slot = (first + i) % slots;
        scores[i] = dotF16(q, keys + slot * stride, headDim) * scale;
        maxScore = std::max(maxScore, scores[i]);
    }
    float total = 0;
    for (size_t i = 0; i < count; i++) total += (scores[i] = std::exp(scores[i] - maxScore));
    std::fill(out, out + headDim, 0.0f);
    for (size_t i = 0; i < count; i++) axpyF16(out, scores[i], values + ((first + i) % slots) * stride, headDim);
    return total;
}

Matrix quantizedMatrix(const ModelFile &model, const std::string &name, size_t rows, size_t cols) {
    const Matrix m = loadMatrix(model, name, rows, cols);
    if (!isQuantized(m.dtype))
        throw std::runtime_error("engine: " + name + " is " + dtypeName(m.dtype) + ": convert the model with --dtype q4 or q8");
    return m;
}

} // namespace pi::ops
