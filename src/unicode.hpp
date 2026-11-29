#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace pi::unicode {

// The classes the tokenizer's split regex tells apart: \p{L}, \p{N}, \s and the rest.
enum class CharClass : uint8_t { Other, Letter, Number, Space };

struct ClassRange {
    uint32_t first, last;
    CharClass cls;
};

// Sorted, non-overlapping; code points not listed are Other. In unicode_tables.cpp (generated).
extern const ClassRange kClassRanges[];
extern const size_t kClassRangeCount;

CharClass charClass(uint32_t cp);

constexpr uint32_t kInvalid = 0xFFFFFFFF;

// Decodes one code point at s[pos]. Invalid UTF-8 (bad lead or continuation byte, overlong form,
// surrogate, > U+10FFFF, truncated) gives kInvalid with length 1, so every byte is consumed once.
uint32_t decodeUtf8(std::string_view s, size_t pos, size_t &length);

} // namespace pi::unicode
