#pragma once

#include "dtype.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

// Quantized matrices: blocks of 32 weights along a row with one f16 scale each (w = scale * q), and
// rows packed four at a time so that one 16-byte load holds 4 consecutive weights of 4 rows. An sdot
// against 4 activation bytes (one lane) then yields the partial sums of 4 rows in its 4 lanes, with no
// horizontal adds.
//
// A matrix [rows, cols] (rows % 4 == 0, cols % 32 == 0) is rows/4 row groups, one after the other. A row
// group is its blocks' quants, block after block, then the blocks' scales:
//
//   quants: per block b, the interleaved sequence S[g*16 + r*4 + i] = q[row r][32b + 4g + i], g = 0..7
//     Q8: S as int8, 128 bytes
//     Q4: 64 bytes = 4 vectors of 16; byte k of vector j holds S[16j + k] + 8 in its low nibble and
//         S[16(j+4) + k] + 8 in its high nibble (q in -8..7)
//   scales: per block b, 4 f16 (rows 0..3)
namespace pi {

inline constexpr size_t kQuantBlock = 32;
inline constexpr size_t kQuantRows = 4;

bool isQuantized(DType t);
bool canQuantize(size_t rows, size_t cols);
size_t quantBlockBytes(DType t); // quants of one block of a row group (Q8 128, Q4 64)
size_t rowGroupBytes(DType t, size_t cols);
size_t quantizedBytes(DType t, size_t rows, size_t cols);
// Bytes of a tensor of any dtype; a quantized one must be 2-D.
uint64_t tensorBytes(DType t, const std::vector<uint64_t> &shape);

enum class Q4Scale {
    MaxAbs, // q4_0: the largest-magnitude weight maps to -8
    BestFit // the scale (from a small set around MaxAbs) with the least squared error
};

// One block of 32 weights (Q8 or Q4): its quants into q, its scale returned as stored (f16).
uint16_t quantizeBlock(const float *w, DType t, Q4Scale mode, int8_t *q);

// Quantizes `rows` rows of f32 (row-major) into `dst`, quantizedBytes(t, rows, cols) bytes.
void quantizeMatrix(const float *src, size_t rows, size_t cols, DType t, uint8_t *dst, Q4Scale q4 = Q4Scale::BestFit);

// Dequantizes row group `group` (rows 4*group .. 4*group+3) into out[4][cols].
void dequantizeRowGroup(const uint8_t *matrix, DType t, size_t cols, size_t group, float *out);
void dequantizeRow(const uint8_t *matrix, DType t, size_t cols, size_t row, float *out);

} // namespace pi
