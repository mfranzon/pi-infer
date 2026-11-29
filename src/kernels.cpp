#include "kernels.hpp"
#include "quant.hpp"

#include <arm_neon.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace pi {

void quantizeActivations(std::span<const float> x, QuantizedActivations &out) {
    if (x.size() % kQuantBlock != 0) throw std::runtime_error("quantizeActivations: size not a multiple of 32");
    const size_t blocks = x.size() / kQuantBlock;
    out.size = x.size();
    out.q.resize(x.size());
    out.scale.resize(blocks);
    out.sum.resize(blocks);
    for (size_t b = 0; b < blocks; b++) {
        const float *in = x.data() + b * kQuantBlock;
        float32x4_t amax = vdupq_n_f32(0);
        for (size_t i = 0; i < kQuantBlock; i += 4) amax = vmaxq_f32(amax, vabsq_f32(vld1q_f32(in + i)));
        const float d = vmaxvq_f32(amax) / 127.0f;
        const float inv = d > 0 ? 1.0f / d : 0.0f;
        int8_t *q = out.q.data() + b * kQuantBlock;
        int32x4_t sum = vdupq_n_s32(0);
        for (size_t i = 0; i < kQuantBlock; i += 8) {
            // round to nearest, ties away from zero
            const int32x4_t a = vcvtaq_s32_f32(vmulq_n_f32(vld1q_f32(in + i), inv));
            const int32x4_t c = vcvtaq_s32_f32(vmulq_n_f32(vld1q_f32(in + i + 4), inv));
            sum = vaddq_s32(sum, vaddq_s32(a, c));
            const int16x8_t h = vcombine_s16(vmovn_s32(a), vmovn_s32(c));
            vst1_s8(q + i, vmovn_s16(h));
        }
        out.scale[b] = d;
        out.sum[b] = vaddvq_s32(sum);
    }
}

namespace {

void matvecQ4(const Matrix &w, const QuantizedActivations &x, size_t groupBegin, size_t groupEnd, float *y) {
    const size_t blocks = w.cols / kQuantBlock, groupBytes = rowGroupBytes(DType::Q4, w.cols);
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    for (size_t g = groupBegin; g < groupEnd; g++) {
        const uint8_t *quants = w.data + g * groupBytes;
        const float16_t *scales = reinterpret_cast<const float16_t *>(quants + blocks * 64);
        // the 4 rows' integer dot products of block b (before the -8 offset)
        const auto blockDot = [&](size_t b) {
            const uint8_t *p = quants + b * 64;
            const int8x16_t x0 = vld1q_s8(x.q.data() + b * kQuantBlock);
            const int8x16_t x1 = vld1q_s8(x.q.data() + b * kQuantBlock + 16);
            const uint8x16_t v0 = vld1q_u8(p), v1 = vld1q_u8(p + 16), v2 = vld1q_u8(p + 32), v3 = vld1q_u8(p + 48);
            // two chains so consecutive sdots do not wait on each other
            int32x4_t lo = vdupq_n_s32(0), hi = vdupq_n_s32(0);
            lo = vdotq_laneq_s32(lo, vreinterpretq_s8_u8(vandq_u8(v0, mask)), x0, 0);
            hi = vdotq_laneq_s32(hi, vreinterpretq_s8_u8(vshrq_n_u8(v0, 4)), x1, 0);
            lo = vdotq_laneq_s32(lo, vreinterpretq_s8_u8(vandq_u8(v1, mask)), x0, 1);
            hi = vdotq_laneq_s32(hi, vreinterpretq_s8_u8(vshrq_n_u8(v1, 4)), x1, 1);
            lo = vdotq_laneq_s32(lo, vreinterpretq_s8_u8(vandq_u8(v2, mask)), x0, 2);
            hi = vdotq_laneq_s32(hi, vreinterpretq_s8_u8(vshrq_n_u8(v2, 4)), x1, 2);
            lo = vdotq_laneq_s32(lo, vreinterpretq_s8_u8(vandq_u8(v3, mask)), x0, 3);
            hi = vdotq_laneq_s32(hi, vreinterpretq_s8_u8(vshrq_n_u8(v3, 4)), x1, 3);
            return vsubq_s32(vaddq_s32(lo, hi), vdupq_n_s32(8 * x.sum[b]));
        };
        // two blocks per iteration, two accumulators: independent work for the out-of-order core
        float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
        size_t b = 0;
        for (; b + 2 <= blocks; b += 2) {
            const int32x4_t d0 = blockDot(b), d1 = blockDot(b + 1);
            const float16x8_t s = vld1q_f16(scales + b * 4);
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(d0), vmulq_n_f32(vcvt_f32_f16(vget_low_f16(s)), x.scale[b]));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(d1), vmulq_n_f32(vcvt_high_f32_f16(s), x.scale[b + 1]));
        }
        if (b < blocks)
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(blockDot(b)), vmulq_n_f32(vcvt_f32_f16(vld1_f16(scales + b * 4)), x.scale[b]));
        vst1q_f32(y + g * kQuantRows, vaddq_f32(acc0, acc1));
    }
}

void matvecQ8(const Matrix &w, const QuantizedActivations &x, size_t groupBegin, size_t groupEnd, float *y) {
    const size_t blocks = w.cols / kQuantBlock, groupBytes = rowGroupBytes(DType::Q8, w.cols);
    for (size_t g = groupBegin; g < groupEnd; g++) {
        const uint8_t *quants = w.data + g * groupBytes;
        const float16_t *scales = reinterpret_cast<const float16_t *>(quants + blocks * 128);
        float32x4_t acc = vdupq_n_f32(0);
        for (size_t b = 0; b < blocks; b++) {
            const int8_t *p = reinterpret_cast<const int8_t *>(quants + b * 128);
            const int8x16_t x0 = vld1q_s8(x.q.data() + b * kQuantBlock);
            const int8x16_t x1 = vld1q_s8(x.q.data() + b * kQuantBlock + 16);
            int32x4_t lo = vdupq_n_s32(0), hi = vdupq_n_s32(0);
            lo = vdotq_laneq_s32(lo, vld1q_s8(p), x0, 0);
            hi = vdotq_laneq_s32(hi, vld1q_s8(p + 64), x1, 0);
            lo = vdotq_laneq_s32(lo, vld1q_s8(p + 16), x0, 1);
            hi = vdotq_laneq_s32(hi, vld1q_s8(p + 80), x1, 1);
            lo = vdotq_laneq_s32(lo, vld1q_s8(p + 32), x0, 2);
            hi = vdotq_laneq_s32(hi, vld1q_s8(p + 96), x1, 2);
            lo = vdotq_laneq_s32(lo, vld1q_s8(p + 48), x0, 3);
            hi = vdotq_laneq_s32(hi, vld1q_s8(p + 112), x1, 3);
            const float32x4_t scale = vmulq_n_f32(vcvt_f32_f16(vld1_f16(scales + b * 4)), x.scale[b]);
            acc = vfmaq_f32(acc, vcvtq_f32_s32(vaddq_s32(lo, hi)), scale);
        }
        vst1q_f32(y + g * kQuantRows, acc);
    }
}

} // namespace

void matvecRowGroups(const Matrix &w, const QuantizedActivations &x, size_t groupBegin, size_t groupEnd, float *y) {
    if (x.size != w.cols) throw std::runtime_error("matvec: activation size does not match the matrix");
    if (w.dtype == DType::Q4) matvecQ4(w, x, groupBegin, groupEnd, y);
    else if (w.dtype == DType::Q8) matvecQ8(w, x, groupBegin, groupEnd, y);
    else throw std::runtime_error(std::string("matvec: no kernel for ") + dtypeName(w.dtype));
}

void matvec(ThreadPool &pool, std::span<const Product> products, const QuantizedActivations &x) {
    size_t totalGroups = 0;
    for (const Product &p : products) {
        if (p.w->cols != x.size) throw std::runtime_error("matvec: activation size does not match the matrix");
        if (!isQuantized(p.w->dtype)) throw std::runtime_error(std::string("matvec: no kernel for ") + dtypeName(p.w->dtype));
        totalGroups += p.w->rows / kQuantRows;
    }
    pool.parallelFor(totalGroups, 1, [&](size_t begin, size_t end) {
        // walk the products' row groups as one concatenated range
        size_t first = 0;
        for (const Product &p : products) {
            const size_t groups = p.w->rows / kQuantRows, last = first + groups;
            if (begin < last && end > first)
                matvecRowGroups(*p.w, x, std::max(begin, first) - first, std::min(end, last) - first, p.y);
            first = last;
        }
    });
}

} // namespace pi
