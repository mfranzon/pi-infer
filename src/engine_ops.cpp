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

namespace {

// G query heads at once (G <= 4), headDim a multiple of 16. Keys: G * 2 independent FMA chains per position,
// each key loaded and widened once. Values: 16 dimensions at a time, G * 4 accumulators in registers across
// all positions, so out is written once.
template <size_t G>
void attendHeads(const float *q, const uint16_t *keys, const uint16_t *values, size_t first, size_t count,
    size_t slots, size_t stride, size_t headDim, float scale, float *scores, float *out, float *totals) {
    size_t slot = first % slots;
    for (size_t i = 0; i < count; i++) {
        const uint16_t *k = keys + slot * stride;
        float32x4_t a[G][2];
        for (size_t g = 0; g < G; g++) a[g][0] = a[g][1] = vdupq_n_f32(0);
        for (size_t j = 0; j < headDim; j += 8) {
            const float16x8_t kk = vld1q_f16(reinterpret_cast<const float16_t *>(k + j));
            const float32x4_t k0 = vcvt_f32_f16(vget_low_f16(kk)), k1 = vcvt_high_f32_f16(kk);
            for (size_t g = 0; g < G; g++) {
                a[g][0] = vfmaq_f32(a[g][0], vld1q_f32(q + g * headDim + j), k0);
                a[g][1] = vfmaq_f32(a[g][1], vld1q_f32(q + g * headDim + j + 4), k1);
            }
        }
        for (size_t g = 0; g < G; g++) scores[i * G + g] = vaddvq_f32(vaddq_f32(a[g][0], a[g][1])) * scale;
        if (++slot == slots) slot = 0;
    }

    for (size_t g = 0; g < G; g++) {
        float maxScore = -INFINITY;
        for (size_t i = 0; i < count; i++) maxScore = std::max(maxScore, scores[i * G + g]);
        float total = 0;
        for (size_t i = 0; i < count; i++) total += (scores[i * G + g] = std::exp(scores[i * G + g] - maxScore));
        totals[g] = total;
    }

    for (size_t j = 0; j < headDim; j += 16) {
        float32x4_t a[G][4];
        for (size_t g = 0; g < G; g++) a[g][0] = a[g][1] = a[g][2] = a[g][3] = vdupq_n_f32(0);
        slot = first % slots;
        for (size_t i = 0; i < count; i++) {
            const float16_t *v = reinterpret_cast<const float16_t *>(values + slot * stride + j);
            const float16x8_t v0 = vld1q_f16(v), v1 = vld1q_f16(v + 8);
            const float32x4_t w[4] = {vcvt_f32_f16(vget_low_f16(v0)), vcvt_high_f32_f16(v0),
                vcvt_f32_f16(vget_low_f16(v1)), vcvt_high_f32_f16(v1)};
            for (size_t g = 0; g < G; g++) {
                const float p = scores[i * G + g];
                for (size_t r = 0; r < 4; r++) a[g][r] = vfmaq_n_f32(a[g][r], w[r], p);
            }
            if (++slot == slots) slot = 0;
        }
        for (size_t g = 0; g < G; g++)
            for (size_t r = 0; r < 4; r++) vst1q_f32(out + g * headDim + j + 4 * r, a[g][r]);
    }
}

} // namespace

void attendF16(const float *q, size_t heads, const uint16_t *keys, const uint16_t *values, size_t first,
    size_t count, size_t slots, size_t stride, size_t headDim, float scale, float *scores, float *out, float *totals) {
    for (size_t h = 0; h < heads;) {
        const size_t o = h * headDim;
        const size_t left = heads - h;
        if (left >= 4) {
            attendHeads<4>(q + o, keys, values, first, count, slots, stride, headDim, scale, scores, out + o, totals + h);
            h += 4;
        } else if (left >= 2) {
            attendHeads<2>(q + o, keys, values, first, count, slots, stride, headDim, scale, scores, out + o, totals + h);
            h += 2;
        } else {
            attendHeads<1>(q + o, keys, values, first, count, slots, stride, headDim, scale, scores, out + o, totals + h);
            h += 1;
        }
    }
}

Matrix quantizedMatrix(const ModelFile &model, const std::string &name, size_t rows, size_t cols) {
    const Matrix m = loadMatrix(model, name, rows, cols);
    if (!isQuantized(m.dtype))
        throw std::runtime_error("engine: " + name + " is " + dtypeName(m.dtype) + ": convert the model with --dtype q4 or q8");
    return m;
}

} // namespace pi::ops
