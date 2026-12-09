#include "qwen4_kernels.hpp"
#include "engine_ops.hpp"
#include "quant.hpp"

#include <arm_neon.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace pi::qwen4 {

float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float silu(float x) { return x / (1.0f + std::exp(-x)); }

namespace {

// exp(x) for four lanes: x = n ln2 + r, |r| <= ln2 / 2, exp(r) by a degree-6 polynomial, scaled by 2^n.
inline float32x4_t exp4(float32x4_t x) {
    x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(87.0f)), vdupq_n_f32(-87.0f));
    const float32x4_t n = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.44269504089f)));
    float32x4_t r = vfmsq_f32(x, n, vdupq_n_f32(0.693145751953125f));
    r = vfmsq_f32(r, n, vdupq_n_f32(1.428606765330187e-6f));
    float32x4_t p = vdupq_n_f32(1.0f / 720.0f);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 120.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    const int32x4_t scale = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(scale));
}

inline float32x4_t sigmoid4(float32x4_t x) {
    return vdivq_f32(vdupq_n_f32(1.0f), vaddq_f32(vdupq_n_f32(1.0f), exp4(vnegq_f32(x))));
}

} // namespace

void sigmoidInPlace(float *x, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(x + i, sigmoid4(vld1q_f32(x + i)));
    for (; i < n; i++) x[i] = sigmoid(x[i]);
}

void siluInPlace(float *x, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const float32x4_t v = vld1q_f32(x + i);
        vst1q_f32(x + i, vmulq_f32(v, sigmoid4(v)));
    }
    for (; i < n; i++) x[i] = silu(x[i]);
}

void siluMul(const float *a, const float *b, float *out, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const float32x4_t v = vld1q_f32(a + i);
        vst1q_f32(out + i, vmulq_f32(vmulq_f32(v, sigmoid4(v)), vld1q_f32(b + i)));
    }
    for (; i < n; i++) out[i] = silu(a[i]) * b[i];
}

void matvecEach(ThreadPool &pool, std::span<const EachProduct> products, int threads) {
    size_t total = 0;
    for (const EachProduct &p : products) total += p.w->rows / kQuantRows;
    pool.parallelFor(
        total, 1,
        [&](size_t begin, size_t end) {
            size_t first = 0;
            for (const EachProduct &p : products) {
                const size_t groups = p.w->rows / kQuantRows, last = first + groups;
                if (begin < last && end > first)
                    matvecRowGroups(*p.w, *p.x, std::max(begin, first) - first, std::min(end, last) - first, p.y);
                first = last;
            }
        },
        threads);
}

void deltaHead(float *state, const float *q, const float *k, const float *v, float decay, float beta, size_t dk,
    size_t dv, float *o) {
    float mem[512] = {}; // Sᵀk, then the delta
    if (dv > 512) throw std::runtime_error("qwen4 engine: value head too wide");
    for (size_t i = 0; i < dk; i++) {
        float *row = state + i * dv;
        const float ki = k[i];
        for (size_t j = 0; j < dv; j += 4) {
            const float32x4_t r = vmulq_n_f32(vld1q_f32(row + j), decay);
            vst1q_f32(row + j, r);
            vst1q_f32(mem + j, vfmaq_n_f32(vld1q_f32(mem + j), r, ki));
        }
    }
    for (size_t j = 0; j < dv; j++) mem[j] = (v[j] - mem[j]) * beta;
    std::fill(o, o + dv, 0.0f);
    for (size_t i = 0; i < dk; i++) {
        float *row = state + i * dv;
        const float ki = k[i], qi = q[i];
        for (size_t j = 0; j < dv; j += 4) {
            const float32x4_t r = vfmaq_n_f32(vld1q_f32(row + j), vld1q_f32(mem + j), ki);
            vst1q_f32(row + j, r);
            vst1q_f32(o + j, vfmaq_n_f32(vld1q_f32(o + j), r, qi));
        }
    }
}

void matvecF32(const Matrix &w, const float *x, float *y) {
    if (w.dtype != DType::F32) throw std::runtime_error("qwen4 engine: expected an f32 matrix");
    const float *m = reinterpret_cast<const float *>(w.data);
    for (size_t r = 0; r < w.rows; r++) y[r] = ops::dot(m + r * w.cols, x, w.cols);
}

} // namespace pi::qwen4
