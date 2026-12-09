#include "dtype.hpp"

#include <stdexcept>
#include <string>

namespace pi {

size_t dtypeSize(DType t) {
    switch (t) {
    case DType::F32: return 4;
    case DType::F16: return 2;
    case DType::BF16: return 2;
    case DType::I64: return 8;
    case DType::Q8:
    case DType::Q4:
    case DType::Q2:
    case DType::Q2K:
    case DType::Q3K: break;
    }
    throw std::runtime_error(std::string("no element size for dtype ") + dtypeName(t));
}

const char *dtypeName(DType t) {
    switch (t) {
    case DType::F32: return "f32";
    case DType::F16: return "f16";
    case DType::BF16: return "bf16";
    case DType::Q8: return "q8";
    case DType::Q4: return "q4";
    case DType::I64: return "i64";
    case DType::Q2: return "q2";
    case DType::Q2K: return "q2k";
    case DType::Q3K: return "q3k";
    }
    return "?";
}

bool isValidDType(uint32_t raw) {
    return raw <= uint32_t(DType::Q3K);
}

DType parseDType(std::string_view name) {
    if (name == "f32") return DType::F32;
    if (name == "f16") return DType::F16;
    if (name == "bf16") return DType::BF16;
    if (name == "q8") return DType::Q8;
    if (name == "q4") return DType::Q4;
    if (name == "q2") return DType::Q2;
    if (name == "q2k") return DType::Q2K;
    if (name == "q3k") return DType::Q3K;
    throw std::runtime_error("unknown dtype: " + std::string(name));
}

static float load(const void *src, DType t, size_t i) {
    switch (t) {
    case DType::F32: return static_cast<const float *>(src)[i];
    case DType::F16: return f16ToF32(static_cast<const uint16_t *>(src)[i]);
    case DType::BF16: return bf16ToF32(static_cast<const uint16_t *>(src)[i]);
    default: throw std::runtime_error("convertDType: unsupported dtype");
    }
}

static void store(void *dst, DType t, size_t i, float v) {
    switch (t) {
    case DType::F32: static_cast<float *>(dst)[i] = v; break;
    case DType::F16: static_cast<uint16_t *>(dst)[i] = f32ToF16(v); break;
    case DType::BF16: static_cast<uint16_t *>(dst)[i] = f32ToBf16(v); break;
    default: throw std::runtime_error("convertDType: unsupported dtype");
    }
}

void convertDType(const void *src, DType srcType, void *dst, DType dstType, size_t count) {
    if (srcType == dstType) {
        std::memcpy(dst, src, count * dtypeSize(srcType));
        return;
    }
    for (size_t i = 0; i < count; i++)
        store(dst, dstType, i, load(src, srcType, i));
}

} // namespace pi
