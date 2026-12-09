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
