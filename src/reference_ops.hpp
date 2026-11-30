#pragma once

#include "kernels.hpp"

#include <span>
#include <vector>

// The f32 building blocks of the reference forward passes (src/lfm3.cpp, src/qwen3.cpp), written for
// clarity over speed: sums in double, rows widened from the stored dtype as they are read.
namespace pi::ref {

// y = W x, W [rows, cols], split across ThreadPool::shared(). Quantized matrices are dequantized.
void matvec(const Matrix &w, std::span<const float> x, std::span<float> y);

// y = W x through the decode kernels when W is quantized and useKernels is set (int8 activations,
// `scratch` holding them), else matvec.
void product(const Matrix &w, std::span<const float> x, std::span<float> y, bool useKernels, QuantizedActivations &scratch);

// Row `row` of W, widened to f32.
void readRow(const Matrix &w, size_t row, std::span<float> out);

// HF's RMSNorm: weight * x / sqrt(mean(x^2) + eps), in f32.
void rmsnorm(std::span<float> x, std::span<const float> weight, float eps);

float silu(float x);
float sigmoid(float x);

// HF compute_default_rope_parameters in float32, as torch computes it: invFreq[j] = theta^(-2j / headDim)
// for the first rotatedPairs pairs, 0 (unrotated) for the rest.
std::vector<float> invFrequencies(float theta, int rotatedPairs, int headDim);

// Rotate-half RoPE: pair (j, j + d/2) rotates by pos * invFreq[j].
void rope(std::span<float> head, int pos, const std::vector<float> &invFreq);

// Causal attention of one query head over `n` cached positions: softmax(q·k / sqrt(d)) v into `out`,
// keys and values [n, stride] starting at `keys` / `values` (the head's offset applied).
void attendHead(const float *q, const float *keys, const float *values, size_t n, size_t stride, size_t headDim, float *out);

} // namespace pi::ref
