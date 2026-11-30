#include "unicode.hpp"

#include <algorithm>
#include <vector>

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

namespace {

constexpr uint32_t kSBase = 0xAC00, kLBase = 0x1100, kVBase = 0x1161, kTBase = 0x11A7;
constexpr uint32_t kLCount = 19, kVCount = 21, kTCount = 28, kSCount = kLCount * kVCount * kTCount;
constexpr uint32_t kByteFlag = 0x80000000; // an invalid UTF-8 byte, kept as kByteFlag | byte

bool isHangul(uint32_t cp) { return cp >= kSBase && cp < kSBase + kSCount; }

template <class Range>
const Range *findRange(const Range *ranges, size_t count, uint32_t cp) {
    const Range *end = ranges + count;
    const Range *r = std::upper_bound(ranges, end, cp, [](uint32_t c, const Range &range) { return c < range.first; });
    return r != ranges && cp <= (r - 1)->last ? r - 1 : nullptr;
}

uint8_t combiningClass(uint32_t cp) {
    const CombiningRange *r = findRange(kCombiningRanges, kCombiningRangeCount, cp);
    return r ? r->ccc : 0;
}

void decompose(uint32_t cp, std::vector<uint32_t> &out) {
    if (isHangul(cp)) {
        const uint32_t s = cp - kSBase;
        out.push_back(kLBase + s / (kVCount * kTCount));
        out.push_back(kVBase + s % (kVCount * kTCount) / kTCount);
        if (s % kTCount) out.push_back(kTBase + s % kTCount);
        return;
    }
    const Decomposition *end = kDecompositions + kDecompositionCount;
    const Decomposition *d = std::lower_bound(kDecompositions, end, cp,
        [](const Decomposition &x, uint32_t c) { return x.cp < c; });
    if (d != end && d->cp == cp) out.insert(out.end(), kDecompositionData + d->offset, kDecompositionData + d->offset + d->length);
    else out.push_back(cp);
}

// The primary composite of a pair, or 0.
uint32_t composePair(uint32_t a, uint32_t b) {
    if (a >= kLBase && a < kLBase + kLCount && b >= kVBase && b < kVBase + kVCount)
        return kSBase + ((a - kLBase) * kVCount + (b - kVBase)) * kTCount;
    if (isHangul(a) && (a - kSBase) % kTCount == 0 && b > kTBase && b < kTBase + kTCount) return a + (b - kTBase);
    const Composition *end = kCompositions + kCompositionCount;
    const Composition *c = std::lower_bound(kCompositions, end, std::pair{a, b}, [](const Composition &x, std::pair<uint32_t, uint32_t> key) {
        return x.first != key.first ? x.first < key.first : x.second < key.second;
    });
    return c != end && c->first == a && c->second == b ? c->composite : 0;
}

void appendUtf8(std::string &out, uint32_t cp) {
    if (cp & kByteFlag) out.push_back(static_cast<char>(cp & 0xFF));
    else if (cp < 0x80) out.push_back(static_cast<char>(cp));
    else if (cp < 0x800) out += {char(0xC0 | cp >> 6), char(0x80 | (cp & 0x3F))};
    else if (cp < 0x10000) out += {char(0xE0 | cp >> 12), char(0x80 | (cp >> 6 & 0x3F)), char(0x80 | (cp & 0x3F))};
    else out += {char(0xF0 | cp >> 18), char(0x80 | (cp >> 12 & 0x3F)), char(0x80 | (cp >> 6 & 0x3F)), char(0x80 | (cp & 0x3F))};
}

} // namespace

std::string nfc(std::string_view text) {
    bool stable = true;
    for (size_t pos = 0, len; pos < text.size() && stable; pos += len) {
        if (static_cast<uint8_t>(text[pos]) < 0x80) {
            len = 1;
            continue;
        }
        const uint32_t cp = decodeUtf8(text, pos, len);
        stable = cp == kInvalid || !findRange(kNfcUnstable, kNfcUnstableCount, cp);
    }
    if (stable) return std::string(text);

    // Full canonical decomposition, then each run of non-starters stably sorted by combining class.
    std::vector<uint32_t> cps;
    cps.reserve(text.size());
    for (size_t pos = 0, len; pos < text.size(); pos += len) {
        const uint32_t cp = decodeUtf8(text, pos, len);
        if (cp == kInvalid) cps.push_back(kByteFlag | static_cast<uint8_t>(text[pos]));
        else decompose(cp, cps);
    }
    std::vector<uint8_t> ccc(cps.size());
    for (size_t i = 0; i < cps.size(); i++) ccc[i] = cps[i] & kByteFlag ? 0 : combiningClass(cps[i]);
    for (size_t i = 0; i < cps.size();) {
        if (!ccc[i]) {
            i++;
            continue;
        }
        size_t j = i;
        while (j < cps.size() && ccc[j]) j++;
        for (size_t a = i + 1; a < j; a++) // insertion sort: runs are short, and it is stable
            for (size_t b = a; b > i && ccc[b - 1] > ccc[b]; b--) std::swap(ccc[b - 1], ccc[b]), std::swap(cps[b - 1], cps[b]);
        i = j;
    }

    // Canonical composition: a character joins the last starter unless something in between blocks it
    // (a starter, or a class at least its own). `last` is the class of the last character kept after it.
    std::vector<uint32_t> out;
    out.reserve(cps.size());
    size_t starter = SIZE_MAX;
    uint8_t last = 0;
    for (size_t i = 0; i < cps.size(); i++) {
        const uint32_t cp = cps[i];
        const uint8_t c = ccc[i];
        if (starter != SIZE_MAX && (starter == out.size() - 1 ? last == 0 : last != 0 && last < c)) {
            if (const uint32_t composite = composePair(out[starter], cp)) {
                out[starter] = composite;
                continue;
            }
        }
        if (c == 0) starter = out.size();
        last = c;
        out.push_back(cp);
    }

    std::string result;
    result.reserve(text.size() + 8);
    for (uint32_t cp : out) appendUtf8(result, cp);
    return result;
}

} // namespace pi::unicode
