#include "quant_lowbit.hpp"
#include "quant.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace pi {

void packCodes2(const int8_t *s, uint8_t *out) {
    for (size_t k = 0; k < 16; k++) {
        uint8_t a = 0, b = 0;
        for (size_t j = 0; j < 4; j++) {
            a |= uint8_t((s[16 * j + k] & 3) << (2 * j));
            b |= uint8_t((s[16 * (j + 4) + k] & 3) << (2 * j));
        }
        out[k] = a, out[16 + k] = b;
    }
}

void unpackCodes2(const uint8_t *in, int8_t *s) {
    for (size_t k = 0; k < 16; k++)
        for (size_t j = 0; j < 4; j++) {
            s[16 * j + k] = int8_t(int((in[k] >> (2 * j)) & 3) - (((in[k] >> (2 * j)) & 2) << 1));
            s[16 * (j + 4) + k] = int8_t(int((in[16 + k] >> (2 * j)) & 3) - (((in[16 + k] >> (2 * j)) & 2) << 1));
        }
}

// 3 bits: the low two as in packCodes2, the sign bit of vector j in bit j of byte k of the last 16 bytes.
void packCodes3(const int8_t *s, uint8_t *out) {
    packCodes2(s, out);
    for (size_t k = 0; k < 16; k++) {
        uint8_t h = 0;
        for (size_t j = 0; j < 8; j++) h |= uint8_t(((s[16 * j + k] >> 2) & 1) << j);
        out[32 + k] = h;
    }
}

void unpackCodes3(const uint8_t *in, int8_t *s) {
    for (size_t j = 0; j < 8; j++)
        for (size_t k = 0; k < 16; k++) {
            const int lo = ((j < 4 ? in[k] : in[16 + k]) >> (2 * (j % 4))) & 3, hi = (in[32 + k] >> j) & 1;
            s[16 * j + k] = int8_t(lo | (hi << 2)) - int8_t(hi << 3);
        }
}

namespace {

// Codes s in [lo, hi] for the levels a * (2s + 1); returns the squared error.
double assignOdd(const float *w, float a, int lo, int hi, int8_t *s) {
    double err = 0;
    for (size_t i = 0; i < kQuantBlock; i++) {
        const int v = a > 0 ? std::clamp(int(std::floor(w[i] / (2 * a))), lo, hi) : 0;
        s[i] = int8_t(v);
        const double e = double(w[i]) - double(a) * (2 * v + 1);
        err += e * e;
    }
    return err;
}

// The scale a (before rounding) of the best fit of 32 weights to a * (2s + 1), s in [lo, hi].
float fitOdd(const float *w, int lo, int hi) {
    float amax = 0;
    for (size_t i = 0; i < kQuantBlock; i++) amax = std::max(amax, std::fabs(w[i]));
    if (amax == 0) return 0;
    const int top = 2 * hi + 1; // 3 or 7
    int8_t s[kQuantBlock];
    float best = amax / float(top);
    double bestErr = 1e300;
    for (int k = 0; k <= 12; k++) {
        float a = amax / float(top) * (0.55f + 0.05f * float(k)); // clipping the largest weights often wins
        for (int pass = 0; pass < 3; pass++) {
            assignOdd(w, a, lo, hi, s);
            double num = 0, den = 0;
            for (size_t i = 0; i < kQuantBlock; i++) num += double(w[i]) * (2 * s[i] + 1), den += double((2 * s[i] + 1) * (2 * s[i] + 1));
            if (num > 0) a = float(num / den);
        }
        const double err = assignOdd(w, a, lo, hi, s);
        if (err < bestErr) bestErr = err, best = a;
    }
    return best;
}

// w ~ a * u - mn, u in 0..3, mn >= 0: ggml's make_qkx2_quants idea (candidate scales around the range,
// each refined by least squares), unweighted.
void fitAffine(const float *w, int top, float &a, float &mn) {
    float lo = w[0], hi = w[0];
    for (size_t i = 1; i < kQuantBlock; i++) lo = std::min(lo, w[i]), hi = std::max(hi, w[i]);
    lo = std::min(lo, 0.0f);
    if (hi <= lo) {
        a = 0, mn = -lo;
        return;
    }
    a = (hi - lo) / float(top), mn = -lo;
    double bestErr = 1e300;
    for (int k = 0; k <= 15; k++) {
        const float inv = (-0.5f + 0.1f * float(k) + float(top)) / (hi - lo);
        double sl = 0, sl2 = 0, sxl = 0, sx = 0;
        int l[kQuantBlock];
        for (size_t i = 0; i < kQuantBlock; i++) {
            l[i] = std::clamp(int(std::lround(inv * (w[i] - lo))), 0, top);
            sl += l[i], sl2 += double(l[i]) * l[i], sxl += double(w[i]) * l[i], sx += w[i];
        }
        const double n = kQuantBlock, det = n * sl2 - sl * sl;
        if (det <= 0) continue;
        double scale = (n * sxl - sx * sl) / det, min = (sl2 * sx - sl * sxl) / det;
        if (min > 0) min = 0, scale = sxl / sl2;
        double err = 0;
        for (size_t i = 0; i < kQuantBlock; i++) {
            const double e = scale * l[i] + min - w[i];
            err += e * e;
        }
        if (err < bestErr) bestErr = err, a = float(scale), mn = float(-min);
    }
    if (a < 0) a = 0;
}

// Interleaves 4 rows' codes of one block and packs them.
template <size_t Bits>
void packBlock(const int8_t q[kQuantRows][kQuantBlock], uint8_t *out) {
    int8_t s[kQuantRows * kQuantBlock];
    for (size_t g = 0; g < 8; g++)
        for (size_t r = 0; r < kQuantRows; r++)
            for (size_t i = 0; i < 4; i++) s[g * 16 + r * 4 + i] = q[r][4 * g + i];
    if (Bits == 2) packCodes2(s, out);
    else packCodes3(s, out);
}

template <size_t Bits>
void unpackBlock(const uint8_t *in, int8_t q[kQuantRows][kQuantBlock]) {
    int8_t s[kQuantRows * kQuantBlock];
    if (Bits == 2) unpackCodes2(in, s);
    else unpackCodes3(in, s);
    for (size_t g = 0; g < 8; g++)
        for (size_t r = 0; r < kQuantRows; r++)
            for (size_t i = 0; i < 4; i++) q[r][4 * g + i] = s[g * 16 + r * 4 + i];
}

uint16_t *f16At(uint8_t *p) { return reinterpret_cast<uint16_t *>(p); }
const uint16_t *f16At(const uint8_t *p) { return reinterpret_cast<const uint16_t *>(p); }

void quantizeQ2(const float *src, size_t cols, uint8_t *dst) {
    const size_t blocks = cols / kQuantBlock;
    uint16_t *scales = f16At(dst + blocks * 32);
    for (size_t b = 0; b < blocks; b++) {
        int8_t q[kQuantRows][kQuantBlock];
        for (size_t r = 0; r < kQuantRows; r++) {
            const float *w = src + r * cols + b * kQuantBlock;
            const uint16_t h = f32ToF16(fitOdd(w, -2, 1));
            assignOdd(w, f16ToF32(h), -2, 1, q[r]);
            scales[b * kQuantRows + r] = h;
        }
        packBlock<2>(q, dst + b * 32);
    }
}

void dequantizeQ2(const uint8_t *group, size_t cols, float *out) {
    const size_t blocks = cols / kQuantBlock;
    const uint16_t *scales = f16At(group + blocks * 32);
    for (size_t b = 0; b < blocks; b++) {
        int8_t q[kQuantRows][kQuantBlock];
        unpackBlock<2>(group + b * 32, q);
        for (size_t r = 0; r < kQuantRows; r++) {
            const float d = f16ToF32(scales[b * kQuantRows + r]);
            for (size_t i = 0; i < kQuantBlock; i++) out[r * cols + b * kQuantBlock + i] = d * float(2 * q[r][i] + 1);
        }
    }
}

void quantizeQ2K(const float *src, size_t cols, uint8_t *dst) {
    for (size_t sb = 0; sb < cols / kSuperBlock; sb++) {
        uint8_t *out = dst + sb * kQ2kSuperBytes;
        float a[kQuantRows][8], mn[kQuantRows][8];
        for (size_t r = 0; r < kQuantRows; r++)
            for (size_t b = 0; b < 8; b++) fitAffine(src + r * cols + sb * kSuperBlock + b * 32, 3, a[r][b], mn[r][b]);
        float d[kQuantRows], dmin[kQuantRows];
        uint8_t sc[kQuantRows][8], mq[kQuantRows][8];
        for (size_t r = 0; r < kQuantRows; r++) {
            const float amax = *std::max_element(a[r], a[r] + 8), mmax = *std::max_element(mn[r], mn[r] + 8);
            const uint16_t hd = f32ToF16(amax / 15.0f), hm = f32ToF16(mmax / 15.0f);
            f16At(out + kQ2kD)[r] = hd, f16At(out + kQ2kDMin)[r] = hm;
            d[r] = f16ToF32(hd), dmin[r] = f16ToF32(hm);
            for (size_t b = 0; b < 8; b++) {
                sc[r][b] = d[r] > 0 ? uint8_t(std::clamp(int(std::lround(a[r][b] / d[r])), a[r][b] > 0 ? 1 : 0, 15)) : 0;
                mq[r][b] = dmin[r] > 0 ? uint8_t(std::clamp(int(std::lround(mn[r][b] / dmin[r])), 0, 15)) : 0;
                out[kQ2kScaleMin + b * 4 + r] = uint8_t(sc[r][b] | (mq[r][b] << 4));
            }
        }
        for (size_t b = 0; b < 8; b++) {
            int8_t q[kQuantRows][kQuantBlock];
            for (size_t r = 0; r < kQuantRows; r++) {
                const float A = d[r] * sc[r][b], M = dmin[r] * mq[r][b];
                const float *w = src + r * cols + sb * kSuperBlock + b * 32;
                for (size_t i = 0; i < kQuantBlock; i++)
                    q[r][i] = int8_t((A > 0 ? std::clamp(int(std::lround((w[i] + M) / A)), 0, 3) : 0) - 2);
            }
            packBlock<2>(q, out + b * 32);
        }
    }
}

void dequantizeQ2K(const uint8_t *group, size_t cols, float *out) {
    for (size_t sb = 0; sb < cols / kSuperBlock; sb++) {
        const uint8_t *in = group + sb * kQ2kSuperBytes;
        for (size_t b = 0; b < 8; b++) {
            int8_t q[kQuantRows][kQuantBlock];
            unpackBlock<2>(in + b * 32, q);
            for (size_t r = 0; r < kQuantRows; r++) {
                const uint8_t sm = in[kQ2kScaleMin + b * 4 + r];
                const float A = f16ToF32(f16At(in + kQ2kD)[r]) * float(sm & 15), M = f16ToF32(f16At(in + kQ2kDMin)[r]) * float(sm >> 4);
                for (size_t i = 0; i < kQuantBlock; i++) out[r * cols + sb * kSuperBlock + b * 32 + i] = A * float(q[r][i] + 2) - M;
            }
        }
    }
}

void quantizeQ3K(const float *src, size_t cols, uint8_t *dst) {
    for (size_t sb = 0; sb < cols / kSuperBlock; sb++) {
        uint8_t *out = dst + sb * kQ3kSuperBytes;
        float a[kQuantRows][8], d[kQuantRows];
        uint8_t sc[kQuantRows][8];
        for (size_t r = 0; r < kQuantRows; r++) {
            for (size_t b = 0; b < 8; b++) a[r][b] = fitOdd(src + r * cols + sb * kSuperBlock + b * 32, -4, 3);
            const uint16_t hd = f32ToF16(*std::max_element(a[r], a[r] + 8) / 15.0f);
            f16At(out + kQ3kD)[r] = hd;
            d[r] = f16ToF32(hd);
            for (size_t b = 0; b < 8; b++)
                sc[r][b] = d[r] > 0 ? uint8_t(std::clamp(int(std::lround(a[r][b] / d[r])), a[r][b] > 0 ? 1 : 0, 15)) : 0;
            for (size_t p = 0; p < 4; p++) out[kQ3kScales + p * 4 + r] = uint8_t(sc[r][2 * p] | (sc[r][2 * p + 1] << 4));
        }
        for (size_t b = 0; b < 8; b++) {
            int8_t q[kQuantRows][kQuantBlock];
            for (size_t r = 0; r < kQuantRows; r++)
                assignOdd(src + r * cols + sb * kSuperBlock + b * 32, d[r] * sc[r][b], -4, 3, q[r]);
            packBlock<3>(q, out + b * 48);
        }
    }
}

void dequantizeQ3K(const uint8_t *group, size_t cols, float *out) {
    for (size_t sb = 0; sb < cols / kSuperBlock; sb++) {
        const uint8_t *in = group + sb * kQ3kSuperBytes;
        for (size_t b = 0; b < 8; b++) {
            int8_t q[kQuantRows][kQuantBlock];
            unpackBlock<3>(in + b * 48, q);
            for (size_t r = 0; r < kQuantRows; r++) {
                const uint8_t pair = in[kQ3kScales + (b / 2) * 4 + r];
                const float A = f16ToF32(f16At(in + kQ3kD)[r]) * float(b % 2 ? pair >> 4 : pair & 15);
                for (size_t i = 0; i < kQuantBlock; i++) out[r * cols + sb * kSuperBlock + b * 32 + i] = A * float(2 * q[r][i] + 1);
            }
        }
    }
}

} // namespace

void quantizeRowGroupLowBit(const float *src, size_t cols, DType t, uint8_t *dst) {
    switch (t) {
    case DType::Q2: quantizeQ2(src, cols, dst); break;
    case DType::Q2K: quantizeQ2K(src, cols, dst); break;
    case DType::Q3K: quantizeQ3K(src, cols, dst); break;
    default: throw std::runtime_error("not a low-bit dtype");
    }
}

void dequantizeRowGroupLowBit(const uint8_t *group, DType t, size_t cols, float *out) {
    switch (t) {
    case DType::Q2: dequantizeQ2(group, cols, out); break;
    case DType::Q2K: dequantizeQ2K(group, cols, out); break;
    case DType::Q3K: dequantizeQ3K(group, cols, out); break;
    default: throw std::runtime_error("not a low-bit dtype");
    }
}

} // namespace pi
