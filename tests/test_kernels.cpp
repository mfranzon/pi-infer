#include "kernels.hpp"
#include "quant.hpp"
#include "test.hpp"

#include <cmath>
#include <random>

using namespace pi;

static std::vector<float> randomVector(size_t n, float sigma, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0f, sigma);
    std::vector<float> v(n);
    for (float &x : v) x = normal(rng);
    return v;
}

TEST(kernels_quantize_activations) {
    std::vector<float> x = randomVector(96, 1.0f, 7);
    x[40] = 0; // a block that is not all zero still works; make one all-zero block too
    std::fill(x.begin() + 64, x.end(), 0.0f);
    QuantizedActivations q;
    quantizeActivations(x, q);
    CHECK(q.size == 96 && q.scale.size() == 3 && q.scale[2] == 0.0f && q.sum[2] == 0);
    for (size_t b = 0; b < 2; b++) {
        int32_t sum = 0, peak = 0;
        for (size_t i = 0; i < 32; i++) {
            const int v = q.q[b * 32 + i];
            sum += v;
            peak = std::max(peak, std::abs(v));
            CHECK(std::fabs(v * q.scale[b] - x[b * 32 + i]) <= q.scale[b] * 0.5f * 1.0001f);
        }
        CHECK(sum == q.sum[b] && peak == 127);
    }
    CHECK_THROWS(quantizeActivations(std::vector<float>(40), q));
}

// The kernels against the same arithmetic done in scalar code over the dequantized weights.
static void checkKernel(DType t, size_t rows, size_t cols) {
    const std::vector<float> w = randomVector(rows * cols, 0.02f, 1);
    const std::vector<float> x = randomVector(cols, 1.0f, 2);
    std::vector<uint8_t> packed(quantizedBytes(t, rows, cols));
    quantizeMatrix(w.data(), rows, cols, t, packed.data());
    std::vector<float> dequantized(rows * cols);
    for (size_t g = 0; g < rows / kQuantRows; g++)
        dequantizeRowGroup(packed.data(), t, cols, g, dequantized.data() + g * kQuantRows * cols);
    QuantizedActivations q;
    quantizeActivations(x, q);

    const Matrix m{packed.data(), t, rows, cols};
    std::vector<float> y(rows, NAN), y2(rows, NAN);
    matvecRowGroups(m, q, 0, rows / kQuantRows, y.data());
    ThreadPool pool(3);
    const Product p{&m, y2.data()};
    matvec(pool, std::span(&p, 1), q);
    CHECK(y == y2);
    for (size_t r = 0; r < rows; r++) {
        double expected = 0, magnitude = 0;
        for (size_t c = 0; c < cols; c++) {
            const double term = double(dequantized[r * cols + c]) * q.q[c] * q.scale[c / 32];
            expected += term;
            magnitude += std::fabs(term);
        }
        CHECK(std::fabs(y[r] - expected) <= 1e-5 * magnitude + 1e-7);
    }
}

TEST(kernels_q4) { checkKernel(DType::Q4, 12, 256); }
TEST(kernels_q8) { checkKernel(DType::Q8, 12, 256); }
TEST(kernels_q2) { checkKernel(DType::Q2, 12, 256); checkKernel(DType::Q2, 8, 96); }
TEST(kernels_q2k) { checkKernel(DType::Q2K, 12, 512); }
TEST(kernels_q3k) { checkKernel(DType::Q3K, 12, 512); }

TEST(kernels_fused_products) {
    const size_t cols = 64;
    std::vector<float> wa = randomVector(8 * cols, 0.02f, 3), wb = randomVector(20 * cols, 0.02f, 4);
    std::vector<uint8_t> pa(quantizedBytes(DType::Q4, 8, cols)), pb(quantizedBytes(DType::Q8, 20, cols));
    quantizeMatrix(wa.data(), 8, cols, DType::Q4, pa.data());
    quantizeMatrix(wb.data(), 20, cols, DType::Q8, pb.data());
    const Matrix a{pa.data(), DType::Q4, 8, cols}, b{pb.data(), DType::Q8, 20, cols};
    QuantizedActivations q;
    quantizeActivations(randomVector(cols, 1.0f, 5), q);
    std::vector<float> ya(8), yb(20), ea(8), eb(20);
    matvecRowGroups(a, q, 0, 2, ea.data());
    matvecRowGroups(b, q, 0, 5, eb.data());
    for (int threads : {1, 2, 4, 7}) {
        ThreadPool pool(threads);
        const Product products[] = {{&a, ya.data()}, {&b, yb.data()}};
        std::fill(ya.begin(), ya.end(), NAN);
        std::fill(yb.begin(), yb.end(), NAN);
        matvec(pool, products, q);
        CHECK(ya == ea && yb == eb);
    }
}

// The batched kernels against the same scalar arithmetic, for every tile remainder and several threads.
static void checkMatmul(DType t, size_t rows, size_t cols) {
    const std::vector<float> w = randomVector(rows * cols, 0.02f, 11);
    std::vector<uint8_t> packed(quantizedBytes(t, rows, cols));
    quantizeMatrix(w.data(), rows, cols, t, packed.data());
    std::vector<float> dequantized(rows * cols);
    for (size_t g = 0; g < rows / kQuantRows; g++)
        dequantizeRowGroup(packed.data(), t, cols, g, dequantized.data() + g * kQuantRows * cols);
    const Matrix m{packed.data(), t, rows, cols};
    for (size_t count : {1, 2, 3, 4, 5, 7, 8, 9, 13, 16, 21}) {
        const std::vector<float> x = randomVector(count * cols, 1.0f, uint32_t(20 + count));
        QuantizedActivations q;
        ThreadPool pool(3);
        quantizeActivations(pool, x, count, q);
        CHECK(q.count == count && q.size == cols);
        // each vector quantized as on its own
        for (size_t v = 0; v < count; v++) {
            QuantizedActivations single;
            quantizeActivations(std::span(x).subspan(v * cols, cols), single);
            CHECK(std::equal(single.q.begin(), single.q.end(), q.q.begin() + v * cols));
            CHECK(std::equal(single.scale.begin(), single.scale.end(), q.scale.begin() + v * (cols / 32)));
            CHECK(std::equal(single.sum.begin(), single.sum.end(), q.sum.begin() + v * (cols / 32)));
        }
        std::vector<float> y(count * rows, NAN), y2(count * rows, NAN);
        matmulRowGroups(m, q, 0, rows / kQuantRows, y.data(), rows);
        const Product p{&m, y2.data()};
        matmul(pool, std::span(&p, 1), q, 2);
        CHECK(y == y2);
        for (size_t v = 0; v < count; v++)
            for (size_t r = 0; r < rows; r++) {
                double expected = 0, magnitude = 0;
                for (size_t c = 0; c < cols; c++) {
                    const double term =
                        double(dequantized[r * cols + c]) * q.q[v * cols + c] * q.scale[v * (cols / 32) + c / 32];
                    expected += term;
                    magnitude += std::fabs(term);
                }
                CHECK(std::fabs(y[v * rows + r] - expected) <= 1e-5 * magnitude + 1e-7);
            }
    }
}

TEST(kernels_matmul_q4) { checkMatmul(DType::Q4, 12, 256); }
TEST(kernels_matmul_q8) { checkMatmul(DType::Q8, 12, 256); }
