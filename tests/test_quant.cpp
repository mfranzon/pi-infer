#include "quant.hpp"
#include "quant_lowbit.hpp"
#include "test.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

using namespace pi;

static std::vector<float> randomMatrix(size_t rows, size_t cols, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0f, 0.02f);
    std::vector<float> m(rows * cols);
    for (float &v : m) v = normal(rng);
    return m;
}

static double relativeRmsError(const std::vector<float> &a, const std::vector<float> &b) {
    double err = 0, norm = 0;
    for (size_t i = 0; i < a.size(); i++) err += double(a[i] - b[i]) * (a[i] - b[i]), norm += double(a[i]) * a[i];
    return std::sqrt(err / norm);
}

static std::vector<float> roundTrip(const std::vector<float> &m, size_t rows, size_t cols, DType t, Q4Scale mode) {
    std::vector<uint8_t> packed(quantizedBytes(t, rows, cols));
    quantizeMatrix(m.data(), rows, cols, t, packed.data(), mode);
    std::vector<float> out(rows * cols);
    for (size_t g = 0; g < rows / kQuantRows; g++) dequantizeRowGroup(packed.data(), t, cols, g, out.data() + g * kQuantRows * cols);
    return out;
}

TEST(quant_sizes) {
    CHECK(quantizedBytes(DType::Q8, 8, 64) == 2 * 2 * (128 + 8));
    CHECK(quantizedBytes(DType::Q4, 8, 64) == 2 * 2 * (64 + 8));
    CHECK(tensorBytes(DType::Q4, {2048, 2048}) == 2048ull * 2048 * 18 / 32);
    CHECK(tensorBytes(DType::BF16, {3, 5}) == 30);
    CHECK_THROWS(quantizedBytes(DType::Q4, 6, 64)); // rows not a multiple of 4
    CHECK_THROWS(quantizedBytes(DType::Q8, 8, 48)); // cols not a multiple of 32
    CHECK_THROWS(tensorBytes(DType::Q8, {8, 64, 1}));
}

// Weights that are exact multiples of a power-of-two scale survive both formats exactly, which pins the
// layout: each byte lands where quant.hpp says.
TEST(quant_layout) {
    const size_t rows = 4, cols = 32;
    std::vector<float> m(rows * cols);
    for (size_t r = 0; r < rows; r++)
        for (size_t c = 0; c < cols; c++) m[r * cols + c] = 0.25f * float(int((r * 7 + c * 3) % 16) - 8);
    for (size_t r = 0; r < rows; r++) m[r * cols + r] = -2.0f; // the extreme maps to -8: scale 0.25

    std::vector<uint8_t> q4(quantizedBytes(DType::Q4, rows, cols));
    quantizeMatrix(m.data(), rows, cols, DType::Q4, q4.data(), Q4Scale::MaxAbs);
    for (size_t g = 0; g < 8; g++)
        for (size_t r = 0; r < rows; r++)
            for (size_t i = 0; i < 4; i++) {
                const int q = int(std::lround(m[r * cols + 4 * g + i] / 0.25f));
                const size_t s = g * 16 + r * 4 + i;
                const uint8_t byte = q4[s % 64];
                CHECK((s < 64 ? (byte & 0x0F) : (byte >> 4)) == q + 8);
            }
    uint16_t scale;
    std::memcpy(&scale, q4.data() + 64, 2);
    CHECK(f16ToF32(scale) == 0.25f);
    CHECK(roundTrip(m, rows, cols, DType::Q4, Q4Scale::MaxAbs) == m);

    std::vector<float> row(cols);
    dequantizeRow(q4.data(), DType::Q4, cols, 2, row.data());
    CHECK(std::equal(row.begin(), row.end(), m.begin() + 2 * cols));

    // q8: the extreme is 127/128, so the scale is exactly 1/128
    std::vector<float> m8(rows * cols);
    for (size_t r = 0; r < rows; r++)
        for (size_t c = 0; c < cols; c++) m8[r * cols + c] = float(int((r * 71 + c * 13) % 255) - 127) / 128.0f;
    for (size_t r = 0; r < rows; r++) m8[r * cols + r] = 127.0f / 128.0f;
    std::vector<uint8_t> q8(quantizedBytes(DType::Q8, rows, cols));
    quantizeMatrix(m8.data(), rows, cols, DType::Q8, q8.data());
    for (size_t g = 0; g < 8; g++)
        for (size_t r = 0; r < rows; r++)
            for (size_t i = 0; i < 4; i++) CHECK(int8_t(q8[g * 16 + r * 4 + i]) == int(m8[r * cols + 4 * g + i] * 128.0f));
    std::memcpy(&scale, q8.data() + 128, 2);
    CHECK(f16ToF32(scale) == 1.0f / 128.0f);
    CHECK(roundTrip(m8, rows, cols, DType::Q8, Q4Scale::BestFit) == m8);
}

TEST(quant_error) {
    const size_t rows = 64, cols = 256;
    const std::vector<float> m = randomMatrix(rows, cols, 1);
    const double q8 = relativeRmsError(m, roundTrip(m, rows, cols, DType::Q8, Q4Scale::BestFit));
    const double q4max = relativeRmsError(m, roundTrip(m, rows, cols, DType::Q4, Q4Scale::MaxAbs));
    const double q4best = relativeRmsError(m, roundTrip(m, rows, cols, DType::Q4, Q4Scale::BestFit));
    CHECK(q8 < 0.01);
    CHECK(q4max < 0.15);
    CHECK(q4best < q4max); // never worse block by block, so never worse overall

    std::vector<float> zeros(4 * 32, 0.0f);
    CHECK(roundTrip(zeros, 4, 32, DType::Q4, Q4Scale::BestFit) == zeros);
    CHECK(roundTrip(zeros, 4, 32, DType::Q8, Q4Scale::BestFit) == zeros);
}

// The low-bit formats' sizes: bits per weight as documented in quant.hpp.
TEST(quant_lowbit_sizes) {
    CHECK(quantizedBytes(DType::Q2, 4, 2048) == 2048 / 32 * (32 + 8));            // 2.5 bits/weight
    CHECK(quantizedBytes(DType::Q2K, 4, 2048) == 2048 / 256 * 304);               // 2.375
    CHECK(quantizedBytes(DType::Q3K, 4, 2048) == 2048 / 256 * 408);               // 3.1875
    CHECK(tensorBytes(DType::Q2K, {256, 1024, 2048}) == 256 * quantizedBytes(DType::Q2K, 1024, 2048));
    CHECK(tensorBytes(DType::Q2, {256, 2048, 512}) * 8 == 256ull * 2048 * 512 * 20 / 8); // 2.5 bits
    CHECK_THROWS(quantizedBytes(DType::Q2K, 8, 96)); // super-blocks need cols % 256 == 0
    CHECK_THROWS(quantizedBytes(DType::Q3K, 8, 224));
    CHECK(canQuantize(DType::Q2, 8, 96) && !canQuantize(DType::Q2K, 8, 96));
    CHECK(parseDType("q2") == DType::Q2 && parseDType("q2k") == DType::Q2K && parseDType("q3k") == DType::Q3K);
}

TEST(quant_lowbit_pack) {
    int8_t s[128], back[128];
    uint8_t bytes[48];
    for (int i = 0; i < 128; i++) s[i] = int8_t((i * 5 + i / 16) % 4 - 2);
    packCodes2(s, bytes);
    unpackCodes2(bytes, back);
    CHECK(std::equal(s, s + 128, back));
    // pinned: byte k of vector A holds S[16 j + k] in bits 2j, 2j+1
    for (size_t k = 0; k < 16; k++)
        for (size_t j = 0; j < 4; j++) {
            CHECK(((bytes[k] >> (2 * j)) & 3) == (s[16 * j + k] & 3));
            CHECK(((bytes[16 + k] >> (2 * j)) & 3) == (s[16 * (j + 4) + k] & 3));
        }
    for (int i = 0; i < 128; i++) s[i] = int8_t((i * 3 + i / 8) % 8 - 4);
    packCodes3(s, bytes);
    unpackCodes3(bytes, back);
    CHECK(std::equal(s, s + 128, back));
    for (size_t k = 0; k < 16; k++)
        for (size_t j = 0; j < 8; j++) CHECK(((bytes[32 + k] >> j) & 1) == ((s[16 * j + k] >> 2) & 1));
}

// A row group built by hand from the layout in quant.hpp dequantizes to the formula's weights.
TEST(quant_lowbit_layout) {
    const size_t cols = 256;
    const auto code = [](size_t r, size_t c, int lo, int hi) { return lo + int((r * 5 + c * 7 + c / 32) % size_t(hi - lo + 1)); };
    const auto put16 = [](uint8_t *at, float v) {
        const uint16_t h = f32ToF16(v);
        std::memcpy(at, &h, 2);
    };
    std::vector<float> out(4 * cols);

    { // Q2: blocks of 32 bytes, then 4 f16 per block
        std::vector<uint8_t> g(quantizedBytes(DType::Q2, 4, cols));
        for (size_t b = 0; b < 8; b++) {
            int8_t s[128];
            for (size_t gg = 0; gg < 8; gg++)
                for (size_t r = 0; r < 4; r++)
                    for (size_t i = 0; i < 4; i++) s[gg * 16 + r * 4 + i] = int8_t(code(r, b * 32 + 4 * gg + i, -2, 1));
            packCodes2(s, g.data() + b * 32);
            for (size_t r = 0; r < 4; r++) put16(g.data() + 8 * 32 + (b * 4 + r) * 2, 0.0625f * float(1 + b + r));
        }
        dequantizeRowGroup(g.data(), DType::Q2, cols, 0, out.data());
        for (size_t r = 0; r < 4; r++)
            for (size_t c = 0; c < cols; c++)
                CHECK(out[r * cols + c] == 0.0625f * float(1 + c / 32 + r) * float(2 * code(r, c, -2, 1) + 1));
    }
    { // Q2K
        std::vector<uint8_t> g(quantizedBytes(DType::Q2K, 4, cols));
        for (size_t b = 0; b < 8; b++) {
            int8_t s[128];
            for (size_t gg = 0; gg < 8; gg++)
                for (size_t r = 0; r < 4; r++)
                    for (size_t i = 0; i < 4; i++) s[gg * 16 + r * 4 + i] = int8_t(code(r, b * 32 + 4 * gg + i, -2, 1));
            packCodes2(s, g.data() + b * 32);
            for (size_t r = 0; r < 4; r++) g[kQ2kScaleMin + b * 4 + r] = uint8_t((1 + b + r) | ((15 - b - 2 * r) << 4));
        }
        for (size_t r = 0; r < 4; r++) put16(g.data() + kQ2kD + 2 * r, 0.125f * float(r + 1)), put16(g.data() + kQ2kDMin + 2 * r, 0.25f * float(r + 1));
        dequantizeRowGroup(g.data(), DType::Q2K, cols, 0, out.data());
        for (size_t r = 0; r < 4; r++)
            for (size_t c = 0; c < cols; c++) {
                const size_t b = c / 32;
                const float expected = 0.125f * float(r + 1) * float(1 + b + r) * float(code(r, c, -2, 1) + 2) -
                    0.25f * float(r + 1) * float(15 - b - 2 * r);
                CHECK(out[r * cols + c] == expected);
            }
    }
    { // Q3K
        std::vector<uint8_t> g(quantizedBytes(DType::Q3K, 4, cols));
        for (size_t b = 0; b < 8; b++) {
            int8_t s[128];
            for (size_t gg = 0; gg < 8; gg++)
                for (size_t r = 0; r < 4; r++)
                    for (size_t i = 0; i < 4; i++) s[gg * 16 + r * 4 + i] = int8_t(code(r, b * 32 + 4 * gg + i, -4, 3));
            packCodes3(s, g.data() + b * 48);
        }
        for (size_t r = 0; r < 4; r++) {
            put16(g.data() + kQ3kD + 2 * r, 0.125f * float(r + 1));
            for (size_t p = 0; p < 4; p++) g[kQ3kScales + p * 4 + r] = uint8_t((1 + 2 * p + r) | ((2 + 2 * p + 2 * r) << 4));
        }
        dequantizeRowGroup(g.data(), DType::Q3K, cols, 0, out.data());
        for (size_t r = 0; r < 4; r++)
            for (size_t c = 0; c < cols; c++) {
                const size_t b = c / 32;
                const size_t sc = b % 2 ? 2 + 2 * (b / 2) + 2 * r : 1 + 2 * (b / 2) + r;
                CHECK(out[r * cols + c] == 0.125f * float(r + 1) * float(sc) * float(2 * code(r, c, -4, 3) + 1));
            }
    }
    // a matrix of 8 rows: group 1 starts after group 0's bytes
    const std::vector<float> m = randomMatrix(8, cols, 9);
    std::vector<uint8_t> packed(quantizedBytes(DType::Q2K, 8, cols));
    quantizeMatrix(m.data(), 8, cols, DType::Q2K, packed.data());
    std::vector<float> row(cols), all = roundTrip(m, 8, cols, DType::Q2K, Q4Scale::BestFit);
    dequantizeRow(packed.data(), DType::Q2K, cols, 6, row.data());
    CHECK(std::equal(row.begin(), row.end(), all.begin() + 6 * cols));
}

TEST(quant_lowbit_error) {
    const size_t rows = 64, cols = 512;
    const std::vector<float> m = randomMatrix(rows, cols, 3);
    const double q2 = relativeRmsError(m, roundTrip(m, rows, cols, DType::Q2, Q4Scale::BestFit));
    const double q2k = relativeRmsError(m, roundTrip(m, rows, cols, DType::Q2K, Q4Scale::BestFit));
    const double q3k = relativeRmsError(m, roundTrip(m, rows, cols, DType::Q3K, Q4Scale::BestFit));
    const double q4 = relativeRmsError(m, roundTrip(m, rows, cols, DType::Q4, Q4Scale::BestFit));
    std::printf("    relative rms on gaussian weights: q2 %.4f  q2k %.4f  q3k %.4f  q4 %.4f\n", q2, q2k, q3k, q4);
    CHECK(q2 < 0.45);
    CHECK(q2k < 0.45);
    CHECK(q3k < q2 && q3k < q2k);
    CHECK(q3k < 0.25);
    CHECK(q4 < q3k);

    std::vector<float> zeros(4 * 256, 0.0f);
    for (DType t : {DType::Q2, DType::Q2K, DType::Q3K}) CHECK(roundTrip(zeros, 4, 256, t, Q4Scale::BestFit) == zeros);
}
