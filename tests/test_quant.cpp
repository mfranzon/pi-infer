#include "quant.hpp"
#include "test.hpp"

#include <cmath>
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
