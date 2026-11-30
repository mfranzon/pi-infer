#pragma once

#include "dtype.hpp"
#include "thread_pool.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

// Decode kernels: y = W x for q4 and q8 matrices (layout in quant.hpp) against an activation vector
// quantized to int8 once per input, in blocks of 32 with an f32 scale:
//
//   y[r] = sum_b  wscale[r, b] * xscale[b] * sum_i qw[r, b, i] * qx[b, i]
//
// The inner sums are sdot instructions on the interleaved row groups: one 16-byte weight load holds 4
// weights of 4 rows, and sdot by lane multiplies them with 4 activation bytes, leaving the 4 rows' partial
// sums in the 4 lanes. q4 weights are stored as q + 8 (0..15); the kernel dots the unsigned nibbles and
// subtracts 8 * sum(qx) per block instead of re-centring every weight.
namespace pi {

// A weight matrix [rows, cols], row-major (or packed, for q8 / q4), in the model file.
struct Matrix {
    const uint8_t *data = nullptr;
    DType dtype = DType::F32;
    size_t rows = 0, cols = 0;
};

// `count` vectors of `size` values each, stored one after the other.
struct QuantizedActivations {
    size_t size = 0, count = 0;
    std::vector<int8_t> q;      // [count, size]
    std::vector<float> scale;   // [count, size / 32]
    std::vector<int32_t> sum;   // [count, size / 32], sum of q per block
};

// One vector; x.size() must be a multiple of 32.
void quantizeActivations(std::span<const float> x, QuantizedActivations &out);
// `count` vectors [count, x.size() / count], the vectors split across the pool's threads.
void quantizeActivations(ThreadPool &pool, std::span<const float> x, size_t count, QuantizedActivations &out);

// y[r] for the rows of row groups [groupBegin, groupEnd); w is q4 or q8. Uses the first vector of x.
void matvecRowGroups(const Matrix &w, const QuantizedActivations &x, size_t groupBegin, size_t groupEnd, float *y);

// Several products of the same input in one parallel step, the row groups of all of them split evenly
// across the pool's threads.
struct Product {
    const Matrix *w;
    float *y; // [w->rows]
};
// `threads` > 0 limits the threads used.
void matvec(ThreadPool &pool, std::span<const Product> products, const QuantizedActivations &x, int threads = 0);

// Prefill kernels: the same products for all x.count vectors, y[t * ldy + r]. Each 4-row weight block is
// unpacked once (q4 nibbles to signed int8) and multiplied with a tile of vectors while it sits in
// registers, so the work is compute-bound instead of memory-bound.
void matmulRowGroups(const Matrix &w, const QuantizedActivations &x, size_t groupBegin, size_t groupEnd, float *y,
    size_t ldy);
// y of each product is [x.count, w->rows]. `threads` > 0 limits the threads used.
void matmul(ThreadPool &pool, std::span<const Product> products, const QuantizedActivations &x, int threads = 0);

} // namespace pi
