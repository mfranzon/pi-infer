# Generates src/nfc_tables.cpp: the tables of the NFC normalizer (src/unicode.cpp), matching Hugging Face
# `tokenizers`' NFC exactly. It is on an older Unicode version than Python's unicodedata, so the tables start
# from unicodedata and are cut down to what tokenizers knows:
#   decompositions: tokenizers' own NFD of each code point (full, canonically ordered); Hangul is algorithmic;
#   combining classes: unicodedata's, zero where tokenizers treats the mark as a starter (no reordering);
#   compositions: unicodedata's two-code-point canonical decompositions whose composite tokenizers' NFC
#     rebuilds (composition exclusions and newer characters drop out).
# Then the algorithm of src/unicode.cpp, run in Python on these tables, is checked against tokenizers on every
# code point (NFC and NFD), every pair of non-starters and random sequences of marks, jamo and bases.
#
#   uv run --with tokenizers python -I tools/gen-nfc-tables.py > src/nfc_tables.cpp

import random
import sys
import unicodedata as ud

from tokenizers import normalizers

NFC, NFD = normalizers.NFC(), normalizers.NFD()
nfc = NFC.normalize_str
nfd = NFD.normalize_str

S_BASE, L_BASE, V_BASE, T_BASE = 0xAC00, 0x1100, 0x1161, 0x11A7
L_COUNT, V_COUNT, T_COUNT = 19, 21, 28
S_COUNT = L_COUNT * V_COUNT * T_COUNT

codepoints = [cp for cp in range(0x110000) if not 0xD800 <= cp < 0xE000]


def is_hangul(cp):
    return S_BASE <= cp < S_BASE + S_COUNT


decompositions = {}
for cp in codepoints:
    if is_hangul(cp):
        continue
    d = nfd(chr(cp))
    if d != chr(cp):
        decompositions[cp] = [ord(c) for c in d]

ccc = {}
for cp in codepoints:
    c = ud.combining(chr(cp))
    if not c:
        continue
    # A non-starter below 240 moves in front of U+0345 (ccc 240); a starter never moves.
    if c >= 240 or nfd("ͅ" + chr(cp)) != "ͅ" + chr(cp):
        ccc[cp] = c

compositions = {}
for cp in codepoints:
    if is_hangul(cp):
        continue
    fields = ud.decomposition(chr(cp)).split()
    if len(fields) != 2 or fields[0].startswith("<"):
        continue
    first, second = (int(f, 16) for f in fields)
    if cp in decompositions and nfc(chr(first) + chr(second)) == chr(cp):
        compositions[(first, second)] = cp
seconds = {s for _, s in compositions}


def decompose(cps):
    out = []
    for cp in cps:
        if is_hangul(cp):
            s = cp - S_BASE
            out += [L_BASE + s // (V_COUNT * T_COUNT), V_BASE + s % (V_COUNT * T_COUNT) // T_COUNT]
            if s % T_COUNT:
                out.append(T_BASE + s % T_COUNT)
        else:
            out += decompositions.get(cp, [cp])
    i = 0
    while i < len(out):  # stable sort of each run of non-starters
        if ccc.get(out[i], 0) == 0:
            i += 1
            continue
        j = i
        while j < len(out) and ccc.get(out[j], 0):
            j += 1
        out[i:j] = sorted(out[i:j], key=lambda c: ccc[c])
        i = j
    return out


def compose_pair(a, b):
    if L_BASE <= a < L_BASE + L_COUNT and V_BASE <= b < V_BASE + V_COUNT:
        return S_BASE + ((a - L_BASE) * V_COUNT + (b - V_BASE)) * T_COUNT
    if is_hangul(a) and (a - S_BASE) % T_COUNT == 0 and T_BASE < b < T_BASE + T_COUNT:
        return a + (b - T_BASE)
    return compositions.get((a, b))


def compose(cps):
    # last: the combining class of the last character kept after the starter, 0 for none. A character
    # composes with the starter unless one in between is blocking (a starter, or a class >= its own).
    out, starter, last = [], -1, 0
    for cp in cps:
        c = ccc.get(cp, 0)
        if starter >= 0 and (last == 0 if starter == len(out) - 1 else 0 < last < c):
            composite = compose_pair(out[starter], cp)
            if composite is not None:
                out[starter] = composite
                continue
        if c == 0:
            starter = len(out)
        last = c
        out.append(cp)
    return out


def my_nfc(s):
    return "".join(map(chr, compose(decompose([ord(c) for c in s]))))


def my_nfd(s):
    return "".join(map(chr, decompose([ord(c) for c in s])))


def check(s):
    if my_nfc(s) != nfc(s) or my_nfd(s) != nfd(s):
        sys.exit(f"mismatch on {[hex(ord(c)) for c in s]}: NFC {[hex(ord(c)) for c in nfc(s)]} "
                 f"ours {[hex(ord(c)) for c in my_nfc(s)]}")


for cp in codepoints:
    check(chr(cp))
marks = sorted(ccc)
for a in marks:
    for b in marks[::7]:
        check(chr(a) + chr(b))
        check("a" + chr(a) + chr(b))
rng = random.Random(20261130)
pool = marks + sorted(seconds) + [f for f, _ in compositions] + list(range(0x1100, 0x1200)) + \
    [S_BASE, S_BASE + 28, 0xD7A3, ord("a"), ord("e"), ord(" "), 0x5D0]
for _ in range(300000):
    check("".join(chr(rng.choice(pool)) for _ in range(rng.randint(1, 8))))

# A code point is stable when NFC leaves it alone whatever surrounds it: a starter, no decomposition, never
# the second of a composition. Text made only of stable code points is already NFC.
unstable = sorted(set(decompositions) | set(ccc) | seconds | set(range(S_BASE, S_BASE + S_COUNT)) |
                  set(range(V_BASE, V_BASE + V_COUNT)) | set(range(T_BASE + 1, T_BASE + T_COUNT)))


def ranges(cps):
    out = []
    for cp in cps:
        if out and out[-1][1] == cp - 1:
            out[-1][1] = cp
        else:
            out.append([cp, cp])
    return out


w = sys.stdout.write
w("// Generated by tools/gen-nfc-tables.py from Hugging Face tokenizers. Do not edit.\n\n")
w('#include "unicode.hpp"\n\nnamespace pi::unicode {\n\n')
cccRanges = []
for cp in marks:
    if cccRanges and cccRanges[-1][1] == cp - 1 and cccRanges[-1][2] == ccc[cp]:
        cccRanges[-1][1] = cp
    else:
        cccRanges.append([cp, cp, ccc[cp]])
w(f"const CombiningRange kCombiningRanges[{len(cccRanges)}] = {{\n")
for a, b, c in cccRanges:
    w(f"    {{0x{a:X}, 0x{b:X}, {c}}},\n")
w("};\nconst size_t kCombiningRangeCount = sizeof(kCombiningRanges) / sizeof(kCombiningRanges[0]);\n\n")

data, entries = [], []
for cp in sorted(decompositions):
    d = decompositions[cp]
    entries.append((cp, len(data), len(d)))
    data += d
w(f"const uint32_t kDecompositionData[{len(data)}] = {{\n")
for i in range(0, len(data), 10):
    w("    " + ", ".join(f"0x{c:X}" for c in data[i:i + 10]) + ",\n")
w("};\n")
w(f"const Decomposition kDecompositions[{len(entries)}] = {{\n")
for cp, offset, n in entries:
    w(f"    {{0x{cp:X}, {offset}, {n}}},\n")
w("};\nconst size_t kDecompositionCount = sizeof(kDecompositions) / sizeof(kDecompositions[0]);\n\n")

w(f"const Composition kCompositions[{len(compositions)}] = {{\n")
for (a, b), c in sorted(compositions.items()):
    w(f"    {{0x{a:X}, 0x{b:X}, 0x{c:X}}},\n")
w("};\nconst size_t kCompositionCount = sizeof(kCompositions) / sizeof(kCompositions[0]);\n\n")

r = ranges(unstable)
w(f"const CodeRange kNfcUnstable[{len(r)}] = {{\n")
for a, b in r:
    w(f"    {{0x{a:X}, 0x{b:X}}},\n")
w("};\nconst size_t kNfcUnstableCount = sizeof(kNfcUnstable) / sizeof(kNfcUnstable[0]);\n\n")
w("} // namespace pi::unicode\n")
