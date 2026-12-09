#include "quant.hpp"
#include "quant_lowbit.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <thread>
#include <vector>

namespace pi {

namespace {
bool isSuperBlock(DType t) { return t == DType::Q2K || t == DType::Q3K; }
bool isLowBit(DType t) { return t == DType::Q2 || isSuperBlock(t); }
} // namespace

bool isQuantized(DType t) { return t == DType::Q8 || t == DType::Q4 || isLowBit(t); }

bool canQuantize(size_t rows, size_t cols) { return rows > 0 && rows % kQuantRows == 0 && cols > 0 && cols % kQuantBlock == 0; }

bool canQuantize(DType t, size_t rows, size_t cols) {
    return canQuantize(rows, cols) && (!isSuperBlock(t) || cols % kSuperBlock == 0);
}

size_t quantBlockBytes(DType t) {
    if (t == DType::Q8) return kQuantRows * kQuantBlock;
    if (t == DType::Q4) return kQuantRows * kQuantBlock / 2;
    if (t == DType::Q2 || t == DType::Q2K) return kQuantRows * kQuantBlock / 4;
    if (t == DType::Q3K) return kQuantRows * kQuantBlock * 3 / 8;
    throw std::runtime_error("not a quantized dtype");
}

size_t rowGroupBytes(DType t, size_t cols) {
    if (t == DType::Q2K) return cols / kSuperBlock * kQ2kSuperBytes;
    if (t == DType::Q3K) return cols / kSuperBlock * kQ3kSuperBytes;
    return cols / kQuantBlock * (quantBlockBytes(t) + kQuantRows * 2);
}

size_t quantizedBytes(DType t, size_t rows, size_t cols) {
    if (!canQuantize(t, rows, cols)) throw std::runtime_error("cannot quantize a matrix of this shape");
    return rows / kQuantRows * rowGroupBytes(t, cols);
}

uint64_t tensorBytes(DType t, const std::vector<uint64_t> &shape) {
    uint64_t numel = 1;
    for (uint64_t d : shape) numel *= d;
    if (!isQuantized(t)) return numel * dtypeSize(t);
    if (shape.size() < 2) throw std::runtime_error("a quantized tensor must be a matrix");
    const size_t n = shape.size();
    return numel / (shape[n - 2] * shape[n - 1]) * quantizedBytes(t, shape[n - 2], shape[n - 1]);
}

uint16_t quantizeBlock(const float *w, DType t, Q4Scale mode, int8_t *q) {
    float amax = 0, extreme = 0;
    for (size_t i = 0; i < kQuantBlock; i++)
        if (std::fabs(w[i]) > amax) amax = std::fabs(w[i]), extreme = w[i];
    if (amax == 0) {
        std::fill(q, q + kQuantBlock, 0);
        return f32ToF16(0.0f);
    }
    const int lo = t == DType::Q8 ? -127 : -8, hi = t == DType::Q8 ? 127 : 7;
    // quantizes with the scale as it will be stored; returns the squared error
    const auto apply = [&](float d, int8_t *out) {
        const uint16_t h = f32ToF16(d);
        const float stored = f16ToF32(h);
        double err = 0;
        for (size_t i = 0; i < kQuantBlock; i++) {
            const int v = stored == 0 ? 0 : std::clamp(int(std::lround(w[i] / stored)), lo, hi);
            out[i] = int8_t(v);
            const double e = double(w[i]) - double(stored) * v;
            err += e * e;
        }
        return std::pair{h, err};
    };

    if (t == DType::Q8) return apply(amax / 127.0f, q).first;
    auto [best, bestErr] = apply(extreme / -8.0f, q);
    if (mode == Q4Scale::MaxAbs) return best;
    // the extreme weight mapped to -8.5 .. -6 or 6 .. 7.5 (clamped where it overshoots)
    int8_t trial[kQuantBlock];
    for (int k = -34; k <= 30; k++) {
        const float v = k * 0.25f;
        if (k == -32 || (v > -6.0f && v < 6.0f)) continue;
        const auto [h, err] = apply(extreme / v, trial);
        if (err < bestErr) best = h, bestErr = err, std::copy(trial, trial + kQuantBlock, q);
    }
    return best;
}

namespace {

void quantizeRowGroup(const float *src, size_t cols, DType t, Q4Scale mode, uint8_t *dst) {
    if (isLowBit(t)) {
        quantizeRowGroupLowBit(src, cols, t, dst);
        return;
    }
    const size_t blocks = cols / kQuantBlock, blockBytes = quantBlockBytes(t);
    uint16_t *scales = reinterpret_cast<uint16_t *>(dst + blocks * blockBytes);
    int8_t q[kQuantRows][kQuantBlock];
    for (size_t b = 0; b < blocks; b++) {
        for (size_t r = 0; r < kQuantRows; r++)
            scales[b * kQuantRows + r] = quantizeBlock(src + r * cols + b * kQuantBlock, t, mode, q[r]);
        int8_t s[kQuantRows * kQuantBlock];
        for (size_t g = 0; g < 8; g++)
            for (size_t r = 0; r < kQuantRows; r++)
                for (size_t i = 0; i < 4; i++) s[g * 16 + r * 4 + i] = q[r][4 * g + i];
        uint8_t *out = dst + b * blockBytes;
        if (t == DType::Q8) {
            std::copy(s, s + sizeof s, reinterpret_cast<int8_t *>(out));
        } else {
            for (size_t k = 0; k < 64; k++) {
                const size_t j = k / 16, lane = k % 16;
                out[k] = uint8_t((s[16 * j + lane] + 8) | ((s[16 * (j + 4) + lane] + 8) << 4));
            }
        }
    }
}

} // namespace

void quantizeMatrix(const float *src, size_t rows, size_t cols, DType t, uint8_t *dst, Q4Scale q4) {
    const size_t groups = rows / kQuantRows;
    quantizedBytes(t, rows, cols); // throws for a shape this dtype cannot take
    const size_t groupBytes = rowGroupBytes(t, cols);
    const size_t threads = std::min<size_t>(std::max(1u, std::thread::hardware_concurrency()), groups);
    std::vector<std::thread> pool;
    for (size_t c = 0; c < threads; c++)
        pool.emplace_back([=] {
            for (size_t g = groups * c / threads; g < groups * (c + 1) / threads; g++)
                quantizeRowGroup(src + g * kQuantRows * cols, cols, t, q4, dst + g * groupBytes);
        });
    for (std::thread &th : pool) th.join();
}

void dequantizeRowGroup(const uint8_t *matrix, DType t, size_t cols, size_t group, float *out) {
    if (isLowBit(t)) {
        dequantizeRowGroupLowBit(matrix + group * rowGroupBytes(t, cols), t, cols, out);
        return;
    }
    const size_t blocks = cols / kQuantBlock, blockBytes = quantBlockBytes(t);
    const uint8_t *base = matrix + group * rowGroupBytes(t, cols);
    const uint16_t *scales = reinterpret_cast<const uint16_t *>(base + blocks * blockBytes);
    for (size_t b = 0; b < blocks; b++) {
        const uint8_t *in = base + b * blockBytes;
        int8_t s[kQuantRows * kQuantBlock];
        if (t == DType::Q8) {
            std::copy(in, in + sizeof s, reinterpret_cast<uint8_t *>(s));
        } else {
            for (size_t k = 0; k < 64; k++) {
                const size_t j = k / 16, lane = k % 16;
                s[16 * j + lane] = int8_t((in[k] & 0x0F) - 8);
                s[16 * (j + 4) + lane] = int8_t((in[k] >> 4) - 8);
            }
        }
        for (size_t r = 0; r < kQuantRows; r++) {
            const float d = f16ToF32(scales[b * kQuantRows + r]);
            for (size_t g = 0; g < 8; g++)
                for (size_t i = 0; i < 4; i++) out[r * cols + b * kQuantBlock + 4 * g + i] = d * s[g * 16 + r * 4 + i];
        }
    }
}

void dequantizeRow(const uint8_t *matrix, DType t, size_t cols, size_t row, float *out) {
    std::vector<float> group(kQuantRows * cols);
    dequantizeRowGroup(matrix, t, cols, row / kQuantRows, group.data());
    std::copy_n(group.data() + (row % kQuantRows) * cols, cols, out);
}

} // namespace pi
