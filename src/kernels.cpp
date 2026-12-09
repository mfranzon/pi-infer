#include "kernels.hpp"
#include "kernels_lowbit.hpp"
#include "quant.hpp"

#include <arm_neon.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace pi {

namespace {

// One block of 32 values to int8 with an f32 scale; returns the sum of q.
int32_t quantizeBlock(const float *in, int8_t *q, float &scale) {
    float32x4_t amax = vdupq_n_f32(0);
    for (size_t i = 0; i < kQuantBlock; i += 4) amax = vmaxq_f32(amax, vabsq_f32(vld1q_f32(in + i)));
    const float d = vmaxvq_f32(amax) / 127.0f;
    const float inv = d > 0 ? 1.0f / d : 0.0f;
    int32x4_t sum = vdupq_n_s32(0);
    for (size_t i = 0; i < kQuantBlock; i += 8) {
        // round to nearest, ties away from zero
        const int32x4_t a = vcvtaq_s32_f32(vmulq_n_f32(vld1q_f32(in + i), inv));
        const int32x4_t c = vcvtaq_s32_f32(vmulq_n_f32(vld1q_f32(in + i + 4), inv));
        sum = vaddq_s32(sum, vaddq_s32(a, c));
        const int16x8_t h = vcombine_s16(vmovn_s32(a), vmovn_s32(c));
        vst1_s8(q + i, vmovn_s16(h));
    }
    scale = d;
    return vaddvq_s32(sum);
}

void prepare(size_t total, size_t count, QuantizedActivations &out) {
    if (count == 0 || total % count != 0 || (total / count) % kQuantBlock != 0)
        throw std::runtime_error("quantizeActivations: size not a multiple of 32");
    out.size = total / count;
    out.count = count;
    out.q.resize(total);
    out.scale.resize(total / kQuantBlock);
    out.sum.resize(total / kQuantBlock);
}

} // namespace

void quantizeActivations(std::span<const float> x, QuantizedActivations &out) {
    prepare(x.size(), 1, out);
    for (size_t b = 0; b < x.size() / kQuantBlock; b++)
        out.sum[b] = quantizeBlock(x.data() + b * kQuantBlock, out.q.data() + b * kQuantBlock, out.scale[b]);
}

void quantizeActivations(ThreadPool &pool, std::span<const float> x, size_t count, QuantizedActivations &out) {
    prepare(x.size(), count, out);
    const size_t blocks = out.size / kQuantBlock;
    pool.parallelFor(count * blocks, blocks, [&](size_t begin, size_t end) {
        for (size_t b = begin; b < end; b++)
            out.sum[b] = quantizeBlock(x.data() + b * kQuantBlock, out.q.data() + b * kQuantBlock, out.scale[b]);
    });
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


// The 8 weight vectors of a 4-row block as signed int8: w[j] pairs with lane j of the block's first 16
// activations, w[4 + j] with lane j of the last 16. q4 comes out multiplied by 16 (see unpackQ4).
struct Unpacked {
    int8x16_t w[8];
};

// Stored nibbles are q + 8; xor with 8 turns them into 4-bit two's complement. The high nibble masked in
// place is then 16 q as an int8, and the low one shifted up is too: 3 instructions per 16 bytes, and the
// factor 16 goes into the scale.
inline Unpacked unpackQ4(const uint8_t *p) {
    const uint8x16_t flip = vdupq_n_u8(0x88), high = vdupq_n_u8(0xF0);
    Unpacked u;
    for (int j = 0; j < 4; j++) {
        const uint8x16_t v = veorq_u8(vld1q_u8(p + 16 * j), flip);
        u.w[j] = vreinterpretq_s8_u8(vshlq_n_u8(v, 4));
        u.w[4 + j] = vreinterpretq_s8_u8(vandq_u8(v, high));
    }
    return u;
}

inline Unpacked loadQ8(const uint8_t *p) {
    Unpacked u;
    for (int j = 0; j < 8; j++) u.w[j] = vld1q_s8(reinterpret_cast<const int8_t *>(p) + 16 * j);
    return u;
}

// One row group against the T vectors that start at vector t0: y[t * ldy + 0..3].
template <DType Type, int T>
void tile(const uint8_t *quants, size_t blocks, const QuantizedActivations &x, size_t t0, float *y, size_t ldy) {
    constexpr size_t blockBytes = Type == DType::Q4 ? 64 : 128;
    const float16_t *scales = reinterpret_cast<const float16_t *>(quants + blocks * blockBytes);
    const int8_t *xq = x.q.data() + t0 * x.size;
    const float *xs = x.scale.data() + t0 * blocks;
    const float unit = Type == DType::Q4 ? 1.0f / 16 : 1.0f;
    float32x4_t acc[T];
    for (int t = 0; t < T; t++) acc[t] = vdupq_n_f32(0);
    for (size_t b = 0; b < blocks; b++, xq += kQuantBlock, xs++) {
        const Unpacked u = Type == DType::Q4 ? unpackQ4(quants + b * blockBytes) : loadQ8(quants + b * blockBytes);
        const float32x4_t ws = vmulq_n_f32(vcvt_f32_f16(vld1_f16(scales + b * 4)), unit);
        for (int t = 0; t < T; t++) {
            const int8x16_t x0 = vld1q_s8(xq + t * x.size), x1 = vld1q_s8(xq + t * x.size + 16);
            // one chain per vector: the T vectors are the independent work
            int32x4_t s = vdupq_n_s32(0);
            s = vdotq_laneq_s32(s, u.w[0], x0, 0);
            s = vdotq_laneq_s32(s, u.w[1], x0, 1);
            s = vdotq_laneq_s32(s, u.w[2], x0, 2);
            s = vdotq_laneq_s32(s, u.w[3], x0, 3);
            s = vdotq_laneq_s32(s, u.w[4], x1, 0);
            s = vdotq_laneq_s32(s, u.w[5], x1, 1);
            s = vdotq_laneq_s32(s, u.w[6], x1, 2);
            s = vdotq_laneq_s32(s, u.w[7], x1, 3);
            acc[t] = vfmaq_f32(acc[t], vcvtq_f32_s32(s), vmulq_n_f32(ws, xs[t * blocks]));
        }
    }
    for (int t = 0; t < T; t++) vst1q_f32(y + t * ldy, acc[t]);
}

template <DType Type>
void tileAny(const uint8_t *quants, size_t blocks, const QuantizedActivations &x, size_t t, size_t n, float *y, size_t ldy) {
    switch (n) {
    case 8: tile<Type, 8>(quants, blocks, x, t, y, ldy); break;
    case 7: tile<Type, 7>(quants, blocks, x, t, y, ldy); break;
    case 6: tile<Type, 6>(quants, blocks, x, t, y, ldy); break;
    case 5: tile<Type, 5>(quants, blocks, x, t, y, ldy); break;
    case 4: tile<Type, 4>(quants, blocks, x, t, y, ldy); break;
    case 3: tile<Type, 3>(quants, blocks, x, t, y, ldy); break;
    case 2: tile<Type, 2>(quants, blocks, x, t, y, ldy); break;
    case 1: tile<Type, 1>(quants, blocks, x, t, y, ldy); break;
    default: break;
    }
}

// Cache blocking: a chunk of row groups (~128 KB of weights, kept in L2) is swept by every tile in turn, so
// a tile's activations stay in L1 while the weights are reused from L2, and no cache level has to hold
// every vector's activations at once (with 4 threads at 64 vectors that cost a third of the speed).
constexpr size_t kChunkBytes = 128 * 1024;
constexpr size_t kTile = 8; // vectors per tile: the 8 weight vectors, 8 accumulators and the activations fill the 32 registers

template <DType Type>
void matmulTyped(const Matrix &w, const QuantizedActivations &x, size_t groupBegin, size_t groupEnd, float *y, size_t ldy) {
    const size_t blocks = w.cols / kQuantBlock, groupBytes = rowGroupBytes(Type, w.cols);
    const size_t chunk = std::max<size_t>(1, kChunkBytes / groupBytes);
    for (size_t g0 = groupBegin; g0 < groupEnd; g0 += chunk) {
        const size_t g1 = std::min(groupEnd, g0 + chunk);
        for (size_t t = 0; t < x.count; t += kTile) {
            const size_t n = std::min(kTile, x.count - t);
            for (size_t g = g0; g < g1; g++)
                tileAny<Type>(w.data + g * groupBytes, blocks, x, t, n, y + t * ldy + g * kQuantRows, ldy);
        }
    }
}

size_t checkProducts(std::span<const Product> products, const QuantizedActivations &x) {
    size_t totalGroups = 0;
    for (const Product &p : products) {
        if (p.w->cols != x.size) throw std::runtime_error("matvec: activation size does not match the matrix");
        if (!isQuantized(p.w->dtype)) throw std::runtime_error(std::string("matvec: no kernel for ") + dtypeName(p.w->dtype));
        totalGroups += p.w->rows / kQuantRows;
    }
    return totalGroups;
}

// fn(product, groupBegin, groupEnd) over the products' row groups as one concatenated range, split across
// the pool's threads.
template <typename F>
void forEachShare(ThreadPool &pool, std::span<const Product> products, size_t totalGroups, int threads, F &&fn) {
    pool.parallelFor(
        totalGroups, 1,
        [&](size_t begin, size_t end) {
            size_t first = 0;
            for (const Product &p : products) {
                const size_t groups = p.w->rows / kQuantRows, last = first + groups;
                if (begin < last && end > first) fn(p, std::max(begin, first) - first, std::min(end, last) - first);
                first = last;
            }
        },
        threads);
}

} // namespace

void matvecRowGroups(const Matrix &w, const QuantizedActivations &x, size_t groupBegin, size_t groupEnd, float *y) {
    if (x.size != w.cols) throw std::runtime_error("matvec: activation size does not match the matrix");
    if (w.dtype == DType::Q4) matvecQ4(w, x, groupBegin, groupEnd, y);
    else if (w.dtype == DType::Q8) matvecQ8(w, x, groupBegin, groupEnd, y);
    else if (matvecLowBit(w, x, groupBegin, groupEnd, y)) {}
    else throw std::runtime_error(std::string("matvec: no kernel for ") + dtypeName(w.dtype));
}

void matvec(ThreadPool &pool, std::span<const Product> products, const QuantizedActivations &x, int threads) {
    forEachShare(pool, products, checkProducts(products, x), threads,
        [&](const Product &p, size_t begin, size_t end) { matvecRowGroups(*p.w, x, begin, end, p.y); });
}

void matmulRowGroups(const Matrix &w, const QuantizedActivations &x, size_t groupBegin, size_t groupEnd, float *y,
    size_t ldy) {
    if (x.size != w.cols) throw std::runtime_error("matmul: activation size does not match the matrix");
    if (w.dtype == DType::Q4) matmulTyped<DType::Q4>(w, x, groupBegin, groupEnd, y, ldy);
    else if (w.dtype == DType::Q8) matmulTyped<DType::Q8>(w, x, groupBegin, groupEnd, y, ldy);
    else throw std::runtime_error(std::string("matmul: no kernel for ") + dtypeName(w.dtype));
}

void matmul(ThreadPool &pool, std::span<const Product> products, const QuantizedActivations &x, int threads) {
    forEachShare(pool, products, checkProducts(products, x), threads,
        [&](const Product &p, size_t begin, size_t end) { matmulRowGroups(*p.w, x, begin, end, p.y, p.w->rows); });
}

} // namespace pi
