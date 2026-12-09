#pragma once

#include "dtype.hpp"

#include <cstddef>
#include <cstdint>

// The low-bit formats for Qwen4's routed experts (layouts documented in quant.hpp). Their codes are
// signed two's-complement fields: 2 bits (-2..1) or 3 bits (-4..3). A weight is a scale times the odd
// integer 2s + 1 (Q2, Q3K: levels +-1, +-3 [, +-5, +-7] times the scale) or an offset scale * (s + 2) - min
// (Q2K). Both are one sdot over s plus a multiple of the activation block's sum.
namespace pi {

inline constexpr size_t kSuperBlock = 256; // weights of a row per super-block of Q2K / Q3K
inline constexpr size_t kBlocksPerSuper = kSuperBlock / 32;

// Bytes of one super-block of a row group (4 rows x 256 weights): the quants of its 8 blocks, then metadata.
inline constexpr size_t kQ2kQuants = 8 * 32, kQ2kSuperBytes = kQ2kQuants + 4 * 2 + 4 * 2 + 8 * 4; // 304
inline constexpr size_t kQ3kQuants = 8 * 48, kQ3kSuperBytes = kQ3kQuants + 4 * 2 + 4 * 4;          // 408
// Offsets inside a super-block's metadata
inline constexpr size_t kQ2kD = kQ2kQuants, kQ2kDMin = kQ2kD + 8, kQ2kScaleMin = kQ2kDMin + 8;
inline constexpr size_t kQ3kD = kQ3kQuants, kQ3kScales = kQ3kD + 8;

// One block of a row group: the 128 codes in the interleaved order S[g*16 + r*4 + i] (quant.hpp) as
// 32 bytes (2-bit) or 48 bytes (3-bit).
void packCodes2(const int8_t *s, uint8_t *out);
void unpackCodes2(const uint8_t *in, int8_t *s);
void packCodes3(const int8_t *s, uint8_t *out);
void unpackCodes3(const uint8_t *in, int8_t *s);

// One row group of Q2, Q2K or Q3K from `src` (4 rows of `cols`, row-major) to `dst`.
void quantizeRowGroupLowBit(const float *src, size_t cols, DType t, uint8_t *dst);
// ... and back into out[4][cols].
void dequantizeRowGroupLowBit(const uint8_t *group, DType t, size_t cols, float *out);

} // namespace pi
