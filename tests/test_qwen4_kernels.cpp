#include "qwen4_kernels.hpp"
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

// Products with an input each give what matvec() gives one at a time, whatever the thread count.
TEST(qwen4_matvec_each) {
    const DType types[] = {DType::Q4, DType::Q3K, DType::Q2K};
    const size_t rows[] = {8, 12, 4}, cols = 512;
    std::vector<std::vector<uint8_t>> packed;
    std::vector<Matrix> matrices;
    std::vector<QuantizedActivations> acts(3);
    for (int i = 0; i < 3; i++) {
        const std::vector<float> w = randomVector(rows[i] * cols, 0.02f, 10 + i);
        packed.emplace_back(quantizedBytes(types[i], rows[i], cols));
        quantizeMatrix(w.data(), rows[i], cols, types[i], packed.back().data());
        quantizeActivations(randomVector(cols, 1.0f, 20 + i), acts[i]);
    }
    for (int i = 0; i < 3; i++) matrices.push_back({packed[i].data(), types[i], rows[i], cols});
    std::vector<std::vector<float>> expected, got;
    for (int i = 0; i < 3; i++) {
        expected.emplace_back(rows[i], NAN);
        got.emplace_back(rows[i], NAN);
        matvecRowGroups(matrices[i], acts[i], 0, rows[i] / kQuantRows, expected[i].data());
    }
    for (int threads : {1, 3, 4}) {
        ThreadPool pool(threads);
        qwen4::EachProduct list[3];
        for (int i = 0; i < 3; i++) list[i] = {&matrices[i], &acts[i], got[i].data()};
        qwen4::matvecEach(pool, list);
        for (int i = 0; i < 3; i++) CHECK(got[i] == expected[i]);
    }
}

// The DeltaNet step against the textbook form, S' = decay S + k (beta (v - decay Sᵀk))ᵀ and o = S'ᵀ q.
TEST(qwen4_delta_head) {
    const size_t dk = 16, dv = 12;
    std::vector<float> state = randomVector(dk * dv, 0.5f, 1), q = randomVector(dk, 1, 2), k = randomVector(dk, 1, 3),
                       v = randomVector(dv, 1, 4), o(dv), s = state;
    const float decay = 0.9f, beta = 0.6f;
    qwen4::deltaHead(state.data(), q.data(), k.data(), v.data(), decay, beta, dk, dv, o.data());
    for (float &x : s) x *= decay;
    std::vector<double> mem(dv, 0.0);
    for (size_t i = 0; i < dk; i++)
        for (size_t j = 0; j < dv; j++) mem[j] += double(s[i * dv + j]) * k[i];
    for (size_t j = 0; j < dv; j++) mem[j] = (v[j] - mem[j]) * beta;
    for (size_t i = 0; i < dk; i++)
        for (size_t j = 0; j < dv; j++) s[i * dv + j] += float(double(k[i]) * mem[j]);
    for (size_t j = 0; j < dv; j++) {
        double e = 0;
        for (size_t i = 0; i < dk; i++) e += double(s[i * dv + j]) * q[i];
        CHECK(std::fabs(o[j] - e) < 1e-4);
    }
    for (size_t i = 0; i < dk * dv; i++) CHECK(std::fabs(state[i] - s[i]) < 1e-5);
}

TEST(qwen4_matvec_f32) {
    const std::vector<float> w = randomVector(3 * 40, 1, 5), x = randomVector(40, 1, 6);
    const Matrix m{reinterpret_cast<const uint8_t *>(w.data()), DType::F32, 3, 40};
    float y[3];
    qwen4::matvecF32(m, x.data(), y);
    for (size_t r = 0; r < 3; r++) {
        double e = 0;
        for (size_t c = 0; c < 40; c++) e += double(w[r * 40 + c]) * x[c];
        CHECK(std::fabs(y[r] - e) < 1e-4);
    }
    const Matrix bad{w.data() ? reinterpret_cast<const uint8_t *>(w.data()) : nullptr, DType::Q4, 4, 32};
    CHECK_THROWS(qwen4::matvecF32(bad, x.data(), y));
}

// The NEON exp-based maps against std::exp, over the range the model uses and far outside it.
TEST(qwen4_sigmoid_silu) {
    std::vector<float> x;
    for (float v = -100; v <= 100; v += 0.37f) x.push_back(v);
    for (float v : {0.0f, 1e-6f, -1e-6f, 88.0f, -88.0f}) x.push_back(v);
    std::vector<float> s = x, l = x, m(x.size());
    const std::vector<float> ones(x.size(), 2.0f);
    qwen4::sigmoidInPlace(s.data(), s.size());
    qwen4::siluInPlace(l.data(), l.size());
    qwen4::siluMul(x.data(), ones.data(), m.data(), x.size());
    for (size_t i = 0; i < x.size(); i++) {
        const double sig = 1.0 / (1.0 + std::exp(-double(x[i])));
        CHECK(std::fabs(s[i] - sig) <= 1e-6 * sig + 1e-30);
        CHECK(std::fabs(l[i] - x[i] * sig) <= 1e-6 * std::fabs(x[i] * sig) + 1e-30);
        CHECK(std::fabs(m[i] - 2 * x[i] * sig) <= 2e-6 * std::fabs(x[i] * sig) + 1e-30);
    }
}
