#pragma once

#include "kernels.hpp"
#include "thread_pool.hpp"

#include <cstddef>
#include <span>

// The pieces of the Qwen4 engine (src/qwen4_engine.hpp) that no other model has: products that each bring
// their own int8 activations (the 8 down projections of the chosen experts), the Gated DeltaNet recurrence,
// and the small f32 maps of the stream mixer and PLE.
namespace pi::qwen4 {

// y = W x with W and x of this product alone. The row groups of all products are split evenly across the
// pool's threads (`threads` > 0 limits them), as matvec() does for products of one input.
struct EachProduct {
    const Matrix *w;
    const QuantizedActivations *x;
    float *y; // [w->rows]
};
void matvecEach(ThreadPool &pool, std::span<const EachProduct> products, int threads = 0);

// One value head of the Gated DeltaNet step (src/qwen4.hpp): state S [dk, dv] (row-major) decays by `decay`,
// then S += k ⊗ beta (v - Sᵀk), and o = Sᵀq. dv is a multiple of 4.
void deltaHead(float *state, const float *q, const float *k, const float *v, float decay, float beta, size_t dk,
    size_t dv, float *o);

// y = W x for an f32 matrix [rows, cols] (the few small ones the converter leaves in f32).
void matvecF32(const Matrix &w, const float *x, float *y);

float sigmoid(float x);
float silu(float x);

// The same functions over arrays, in NEON with a polynomial exp (relative error ~2e-7, as std::exp's float form
// to within the model's noise): the scalar exp of the 8192 values a stream mixer maps was 1 ms of a 50 ms token.
void sigmoidInPlace(float *x, size_t n);
void siluInPlace(float *x, size_t n);
void siluMul(const float *a, const float *b, float *out, size_t n); // out = silu(a) * b

} // namespace pi::qwen4
