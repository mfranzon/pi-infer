// Decode kernels for the low-bit expert formats (Q2, Q2K, Q3K; layouts in quant.hpp), same structure as
// matvecQ4 / matvecQ8 in kernels.cpp: sdot of 4-row interleaved weights against int8 activations.
//
// The codes are two's-complement fields, moved to the top of each byte (the field times 64 for 2 bits, times
// 32 for 3 bits) so an int8 is the code times a power of two and sdot needs no re-centring; the power
// goes back out with one shift of the integer sum. An odd level 2 s + 1 is then 2 sum(s x) + sum(x), where
// sum(x) of the block is already in QuantizedActivations.
#include "kernels_lowbit.hpp"
#include "quant.hpp"
#include "quant_lowbit.hpp"

#include <arm_neon.h>

namespace pi {

namespace {

struct Weights {
    int8x16_t w[8]; // w[j] pairs with lane j of the block's first 16 activations (j < 4), of the last 16 (j >= 4)
};

inline void unpack2Vector(uint8x16_t v, int8x16_t *out) {
    const uint8x16_t top = vdupq_n_u8(0xC0);
    out[0] = vreinterpretq_s8_u8(vshlq_n_u8(v, 6));
    out[1] = vreinterpretq_s8_u8(vandq_u8(vshlq_n_u8(v, 4), top));
    out[2] = vreinterpretq_s8_u8(vandq_u8(vshlq_n_u8(v, 2), top));
    out[3] = vreinterpretq_s8_u8(vandq_u8(v, top));
}

// 32 bytes: the 2-bit codes times 64.
inline Weights unpack2(const uint8_t *p) {
    Weights u;
    unpack2Vector(vld1q_u8(p), u.w);
    unpack2Vector(vld1q_u8(p + 16), u.w + 4);
    return u;
}

// 48 bytes: the 3-bit codes times 32 (bits 7..5 hold the field: the sign from the last 16 bytes, then the
// two low bits).
inline Weights unpack3(const uint8_t *p) {
    const uint8x16_t a = vld1q_u8(p), b = vld1q_u8(p + 16), h = vld1q_u8(p + 32);
    const uint8x16_t low = vdupq_n_u8(0x60), sign = vdupq_n_u8(0x80);
    Weights u;
    const uint8x16_t l[8] = {vshlq_n_u8(a, 5), vshlq_n_u8(a, 3), vshlq_n_u8(a, 1), vshrq_n_u8(a, 1),
        vshlq_n_u8(b, 5), vshlq_n_u8(b, 3), vshlq_n_u8(b, 1), vshrq_n_u8(b, 1)};
    const uint8x16_t s[8] = {vshlq_n_u8(h, 7), vshlq_n_u8(h, 6), vshlq_n_u8(h, 5), vshlq_n_u8(h, 4),
        vshlq_n_u8(h, 3), vshlq_n_u8(h, 2), vshlq_n_u8(h, 1), h};
    for (int j = 0; j < 8; j++) u.w[j] = vreinterpretq_s8_u8(vbslq_u8(sign, s[j], vandq_u8(l[j], low)));
    return u;
}

// The 4 rows' sums of weight code * activation over one block.
inline int32x4_t dot(const Weights &u, const int8_t *xq) {
    const int8x16_t x0 = vld1q_s8(xq), x1 = vld1q_s8(xq + 16);
    int32x4_t lo = vdupq_n_s32(0), hi = vdupq_n_s32(0);
    lo = vdotq_laneq_s32(lo, u.w[0], x0, 0);
    hi = vdotq_laneq_s32(hi, u.w[4], x1, 0);
    lo = vdotq_laneq_s32(lo, u.w[1], x0, 1);
    hi = vdotq_laneq_s32(hi, u.w[5], x1, 1);
    lo = vdotq_laneq_s32(lo, u.w[2], x0, 2);
    hi = vdotq_laneq_s32(hi, u.w[6], x1, 2);
    lo = vdotq_laneq_s32(lo, u.w[3], x0, 3);
    hi = vdotq_laneq_s32(hi, u.w[7], x1, 3);
    return vaddq_s32(lo, hi);
}

// 4 bytes (one per row) to 4 floats.
inline float32x4_t bytesToFloat(uint32_t four, uint8_t shift, uint8_t mask) {
    const uint8x8_t v = vreinterpret_u8_u32(vdup_n_u32(four));
    const uint16x4_t w = vget_low_u16(vmovl_u8(v));
    const uint32x4_t r = vmovl_u16(w);
    return vcvtq_f32_u32(vandq_u32(vshlq_u32(r, vdupq_n_s32(-int(shift))), vdupq_n_u32(mask)));
}

inline uint32_t load32(const uint8_t *p) {
    uint32_t v;
    __builtin_memcpy(&v, p, 4);
    return v;
}

void matvecQ2(const Matrix &w, const QuantizedActivations &x, size_t groupBegin, size_t groupEnd, float *y) {
    const size_t blocks = w.cols / kQuantBlock, groupBytes = rowGroupBytes(DType::Q2, w.cols);
    for (size_t g = groupBegin; g < groupEnd; g++) {
        const uint8_t *quants = w.data + g * groupBytes;
        const float16_t *scales = reinterpret_cast<const float16_t *>(quants + blocks * 32);
        float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
        const auto term = [&](size_t b) {
            const int32x4_t s = vshrq_n_s32(dot(unpack2(quants + b * 32), x.q.data() + b * kQuantBlock), 5);
            const int32x4_t odd = vaddq_s32(s, vdupq_n_s32(x.sum[b]));
            return vmulq_f32(vcvtq_f32_s32(odd), vmulq_n_f32(vcvt_f32_f16(vld1_f16(scales + b * 4)), x.scale[b]));
        };
        size_t b = 0;
        for (; b + 2 <= blocks; b += 2) acc0 = vaddq_f32(acc0, term(b)), acc1 = vaddq_f32(acc1, term(b + 1));
        if (b < blocks) acc0 = vaddq_f32(acc0, term(b));
        vst1q_f32(y + g * kQuantRows, vaddq_f32(acc0, acc1));
    }
}

void matvecQ2K(const Matrix &w, const QuantizedActivations &x, size_t groupBegin, size_t groupEnd, float *y) {
    const size_t supers = w.cols / kSuperBlock, groupBytes = rowGroupBytes(DType::Q2K, w.cols);
    for (size_t g = groupBegin; g < groupEnd; g++) {
        float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
        for (size_t sb = 0; sb < supers; sb++) {
            const uint8_t *p = w.data + g * groupBytes + sb * kQ2kSuperBytes;
            const float32x4_t d = vcvt_f32_f16(vld1_f16(reinterpret_cast<const float16_t *>(p + kQ2kD)));
            const float32x4_t dmin = vcvt_f32_f16(vld1_f16(reinterpret_cast<const float16_t *>(p + kQ2kDMin)));
            for (size_t i = 0; i < kBlocksPerSuper; i++) {
                const size_t b = sb * kBlocksPerSuper + i;
                const int32x4_t s = vshrq_n_s32(dot(unpack2(p + i * 32), x.q.data() + b * kQuantBlock), 6);
                const uint32_t sm = load32(p + kQ2kScaleMin + i * 4);
                const float32x4_t A = vmulq_f32(d, bytesToFloat(sm, 0, 15));
                const float32x4_t M = vfmsq_n_f32(vmulq_f32(dmin, bytesToFloat(sm, 4, 15)), A, 2.0f);
                float32x4_t t = vmulq_f32(A, vcvtq_f32_s32(s));
                t = vfmsq_n_f32(t, M, float(x.sum[b]));
                (i & 1 ? acc1 : acc0) = vfmaq_n_f32(i & 1 ? acc1 : acc0, t, x.scale[b]);
            }
        }
        vst1q_f32(y + g * kQuantRows, vaddq_f32(acc0, acc1));
    }
}

void matvecQ3K(const Matrix &w, const QuantizedActivations &x, size_t groupBegin, size_t groupEnd, float *y) {
    const size_t supers = w.cols / kSuperBlock, groupBytes = rowGroupBytes(DType::Q3K, w.cols);
    for (size_t g = groupBegin; g < groupEnd; g++) {
        float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
        for (size_t sb = 0; sb < supers; sb++) {
            const uint8_t *p = w.data + g * groupBytes + sb * kQ3kSuperBytes;
            const float32x4_t d = vcvt_f32_f16(vld1_f16(reinterpret_cast<const float16_t *>(p + kQ3kD)));
            for (size_t i = 0; i < kBlocksPerSuper; i++) {
                const size_t b = sb * kBlocksPerSuper + i;
                const int32x4_t s = vshrq_n_s32(dot(unpack3(p + i * 48), x.q.data() + b * kQuantBlock), 4);
                const int32x4_t odd = vaddq_s32(s, vdupq_n_s32(x.sum[b]));
                const float32x4_t A = vmulq_f32(d, bytesToFloat(load32(p + kQ3kScales + (i / 2) * 4), 4 * (i % 2), 15));
                const float32x4_t t = vmulq_f32(A, vcvtq_f32_s32(odd));
                (i & 1 ? acc1 : acc0) = vfmaq_n_f32(i & 1 ? acc1 : acc0, t, x.scale[b]);
            }
        }
        vst1q_f32(y + g * kQuantRows, vaddq_f32(acc0, acc1));
    }
}

} // namespace

bool matvecLowBit(const Matrix &w, const QuantizedActivations &x, size_t groupBegin, size_t groupEnd, float *y) {
    switch (w.dtype) {
    case DType::Q2: matvecQ2(w, x, groupBegin, groupEnd, y); return true;
    case DType::Q2K: matvecQ2K(w, x, groupBegin, groupEnd, y); return true;
    case DType::Q3K: matvecQ3K(w, x, groupBegin, groupEnd, y); return true;
    default: return false;
    }
}

} // namespace pi
