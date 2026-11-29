#include "unicode.hpp"

#include <algorithm>

namespace pi::unicode {

CharClass charClass(uint32_t cp) {
    const ClassRange *end = kClassRanges + kClassRangeCount;
    const ClassRange *r = std::upper_bound(kClassRanges, end, cp,
        [](uint32_t c, const ClassRange &range) { return c < range.first; });
    if (r == kClassRanges) return CharClass::Other;
    --r;
    return cp <= r->last ? r->cls : CharClass::Other;
}

uint32_t decodeUtf8(std::string_view s, size_t pos, size_t &length) {
    length = 1;
    const auto byte = [&](size_t i) { return static_cast<uint8_t>(s[i]); };
    const uint8_t b0 = byte(pos);
    if (b0 < 0x80) return b0;

    size_t n;
    uint32_t cp, min;
    if ((b0 & 0xE0) == 0xC0) n = 2, cp = b0 & 0x1F, min = 0x80;
    else if ((b0 & 0xF0) == 0xE0) n = 3, cp = b0 & 0x0F, min = 0x800;
    else if ((b0 & 0xF8) == 0xF0) n = 4, cp = b0 & 0x07, min = 0x10000;
    else return kInvalid;
    if (pos + n > s.size()) return kInvalid;
    for (size_t i = 1; i < n; i++) {
        if ((byte(pos + i) & 0xC0) != 0x80) return kInvalid;
        cp = (cp << 6) | (byte(pos + i) & 0x3F);
    }
    if (cp < min || cp > 0x10FFFF || (cp >= 0xD800 && cp < 0xE000)) return kInvalid;
    length = n;
    return cp;
}

} // namespace pi::unicode
