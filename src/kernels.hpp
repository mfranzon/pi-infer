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

struct QuantizedActivations {
    size_t size = 0;
    std::vector<int8_t> q;      // [size]
    std::vector<float> scale;   // [size / 32]
    std::vector<int32_t> sum;   // [size / 32], sum of q per block
};

// x.size() must be a multiple of 32.
void quantizeActivations(std::span<const float> x, QuantizedActivations &out);

// y[r] for the rows of row groups [groupBegin, groupEnd); w is q4 or q8.
void matvecRowGroups(const Matrix &w, const QuantizedActivations &x, size_t groupBegin, size_t groupEnd, float *y);

// Several products of the same input in one parallel step, the row groups of all of them split evenly
// across the pool's threads.
struct Product {
    const Matrix *w;
    float *y; // [w->rows]
};
void matvec(ThreadPool &pool, std::span<const Product> products, const QuantizedActivations &x);

} // namespace pi
