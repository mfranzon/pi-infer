#pragma once

#include "kernels.hpp"
#include "model_file.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// The f32 NEON building blocks of the engines (src/lfm3_engine.cpp, src/qwen3_engine.cpp). Lengths are
// multiples of 4 unless said otherwise; f16 vectors multiples of 8.
namespace pi::ops {

float dot(const float *a, const float *b, size_t n); // any n
float dotF16(const float *q, const uint16_t *k, size_t n);
void axpyF16(float *out, float p, const uint16_t *v, size_t n); // out += p * v
void toF16(const float *in, uint16_t *out, size_t n);
void add(float *x, const float *y, size_t n);

// HF's RMSNorm: weight * x / sqrt(mean(x^2) + eps).
void rmsnorm(float *x, const float *weight, size_t n, float eps);

// HF compute_default_rope_parameters in float32: invFreq[j] = theta^(-2j / headDim) for the first
// rotatedPairs pairs, 0 (unrotated) for the rest.
std::vector<float> invFrequencies(float theta, int rotatedPairs, int headDim);
// cos / sin of position * invFreq[j] per pair (1 and 0 where invFreq is 0).
void ropeTables(int pos, const std::vector<float> &invFreq, float *cos, float *sin);
// Rotate-half RoPE with tables from ropeTables: pair (j, j + headDim / 2) rotates.
void rope(float *head, const float *cos, const float *sin, size_t headDim);

// Attention of one query head over the positions first .. first + count - 1 of a cache of f16 keys and
// values, position p in slot p % slots, rows `stride` apart (keys and values already offset to the head):
// out = sum of exp(q·k * scale - max) v. Returns the sum of the weights, to divide by. `scores` holds count.
float attendF16(const float *q, const uint16_t *keys, const uint16_t *values, size_t first, size_t count,
    size_t slots, size_t stride, size_t headDim, float scale, float *scores, float *out);

// loadMatrix, requiring q4 or q8.
Matrix quantizedMatrix(const ModelFile &model, const std::string &name, size_t rows, size_t cols);

} // namespace pi::ops
