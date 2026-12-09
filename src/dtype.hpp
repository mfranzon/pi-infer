#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>

namespace pi {

enum class DType : uint32_t {
    F32 = 0,
    F16 = 1,
    BF16 = 2,
    // Matrices only, in blocks with scales and rows packed for sdot: layout in quant.hpp.
    Q8 = 3,
    Q4 = 4,
    // Small integer tensors only (Qwen4's n-gram hash constants), copied as they are.
    I64 = 5,
    // Low-bit formats for the routed experts (Qwen4): layouts in quant.hpp.
    Q2 = 6,  // 2 bits, f16 scale per 32:                 2.5 bits/weight
    Q2K = 7, // 2 bits, 256-super-block, 4+4 bit scale/min: 2.375
    Q3K = 8, // 3 bits, 256-super-block, 4 bit scale:       3.1875
};

size_t dtypeSize(DType t); // bytes per element; throws for the quantized types, which have no per-element size
const char *dtypeName(DType t);
bool isValidDType(uint32_t raw);
DType parseDType(std::string_view name); // "f32", "f16", "bf16", "q8", "q4", "q2", "q2k", "q3k" (not i64)

inline float bf16ToF32(uint16_t h) {
    const uint32_t u = uint32_t(h) << 16;
    float f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

// Round to nearest even; NaN stays NaN.
inline uint16_t f32ToBf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x40u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

// The Pi 5 and the Mac are both AArch64, which has native half floats.
inline float f16ToF32(uint16_t h) {
    __fp16 v;
    std::memcpy(&v, &h, sizeof v);
    return float(v);
}

inline uint16_t f32ToF16(float f) {
    const __fp16 v = __fp16(f);
    uint16_t h;
    std::memcpy(&h, &v, sizeof h);
    return h;
}

// Elementwise conversion between F32, F16 and BF16; any dtype with an element size to itself.
void convertDType(const void *src, DType srcType, void *dst, DType dstType, size_t count);

} // namespace pi
