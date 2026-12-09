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
//
// Low-bit formats for Qwen4's routed experts (Q2, Q2K, Q3K; step 9.2 in docs/PLAN.md). Codes are
// two's-complement fields s, packed from the same interleaved sequence S of a block (128 codes of 4 rows):
//     Q2:  2 bits (s in -2..1), f16 scale d per row and block, as Q4's scales: weight = d * (2 s + 1), so the
//          levels are -3d, -d, d, 3d. 32 bytes per block: vector A (bytes 0..15) holds S[16j + k] in bits
//          2j..2j+1 of byte k for j = 0..3, vector B (bytes 16..31) the same for S[16(j+4) + k]. 2.5 bits/weight.
//     Q2K: the same 2-bit blocks, in super-blocks of 8 blocks (256 weights of a row). A row's block has
//          a 4-bit scale sc and a 4-bit min m, and its super-block an f16 d and dmin: weight =
//          d sc (s + 2) - dmin m. Per row group and super-block, 304 bytes: 8 blocks of 32 bytes, d[4] f16,
//          dmin[4] f16, then for each block 4 bytes (rows 0..3), each sc | m << 4. 2.375 bits/weight.
//     Q3K: 3 bits (s in -4..3): per block 48 bytes, the low two bits as Q2 (32 bytes), then 16 bytes in which
//          bit j of byte k is the sign bit of S[16j + k], j = 0..7. A 4-bit scale sc per row and block and an
//          f16 d per row and super-block: weight = d sc (2 s + 1). Per row group and super-block, 408 bytes:
//          8 blocks of 48 bytes, d[4] f16, then 16 bytes: for each pair of blocks p = 0..3 four bytes (rows
//          0..3) holding block 2p's scale in the low nibble and block 2p+1's in the high one. 3.1875 bits/weight.
// A quantized tensor of rank > 2 is [..., rows, cols]: its matrices one after the other (a fused expert tensor).
namespace pi {

inline constexpr size_t kQuantBlock = 32;
inline constexpr size_t kQuantRows = 4;

bool isQuantized(DType t);
bool canQuantize(size_t rows, size_t cols);
bool canQuantize(DType t, size_t rows, size_t cols); // Q2K and Q3K also need cols % 256 == 0
size_t quantBlockBytes(DType t); // quants of one block of a row group (Q8 128, Q4 64, Q2 and Q2K 32, Q3K 48)
size_t rowGroupBytes(DType t, size_t cols);
size_t quantizedBytes(DType t, size_t rows, size_t cols);
// Bytes of a tensor of any dtype; a quantized one must be at least 2-D, its last two dimensions rows and cols.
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
