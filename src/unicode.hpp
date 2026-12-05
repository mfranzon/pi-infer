#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace pi::unicode {

// The classes the tokenizer's split regex tells apart: \p{L}, \p{N}, \s and the rest.
// Mark: \p{M}, which only Qwen4's split pattern tells apart from Other.
enum class CharClass : uint8_t { Other, Letter, Number, Space, Mark };

struct ClassRange {
    uint32_t first, last;
    CharClass cls;
};

// Sorted, non-overlapping; code points not listed are Other. In unicode_tables.cpp (generated).
extern const ClassRange kClassRanges[];
extern const size_t kClassRangeCount;

CharClass charClass(uint32_t cp);

constexpr uint32_t kInvalid = 0xFFFFFFFF;

// NFC as Hugging Face `tokenizers` does it (its Unicode version, not the latest): tables in nfc_tables.cpp,
// generated and checked against it by tools/gen-nfc-tables.py. Invalid UTF-8 bytes pass through unchanged and
// act as starters. Text with no code point NFC could touch is returned as is, without decomposing.
std::string nfc(std::string_view text);

struct CombiningRange {
    uint32_t first, last;
    uint8_t ccc;
};
struct Decomposition {
    uint32_t cp;
    uint16_t offset, length; // into kDecompositionData: the full canonical decomposition, ordered
};
struct Composition {
    uint32_t first, second, composite;
};
struct CodeRange {
    uint32_t first, last;
};
extern const CombiningRange kCombiningRanges[];
extern const size_t kCombiningRangeCount;
extern const uint32_t kDecompositionData[];
extern const Decomposition kDecompositions[];
extern const size_t kDecompositionCount;
extern const Composition kCompositions[]; // sorted by (first, second)
extern const size_t kCompositionCount;
extern const CodeRange kNfcUnstable[];    // code points NFC may change, or that may change their neighbours
extern const size_t kNfcUnstableCount;

// Decodes one code point at s[pos]. Invalid UTF-8 (bad lead or continuation byte, overlong form,
// surrogate, > U+10FFFF, truncated) gives kInvalid with length 1, so every byte is consumed once.
uint32_t decodeUtf8(std::string_view s, size_t pos, size_t &length);

} // namespace pi::unicode
