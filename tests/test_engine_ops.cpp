#include "engine_ops.hpp"
#include "test.hpp"

#include <arm_neon.h>

#include <cmath>
#include <cstring>
#include <random>
#include <vector>

using namespace pi;

static uint16_t f16(float x) {
    const float16_t h = float16_t(x);
    uint16_t bits;
    std::memcpy(&bits, &h, 2);
    return bits;
}

static float f32(uint16_t bits) {
    float16_t h;
    std::memcpy(&h, &bits, 2);
    return float(h);
}

// attendF16 against a scalar softmax-weighted sum: every group size up to 7 (the 4, 2, 1 kernels and their
// mixes), positions that wrap around the slots, the KV head offset inside a wider row.
TEST(attend_f16_matches_scalar) {
    const size_t hd = 32, kvHeads = 2, stride = kvHeads * hd, slots = 11, first = 7, count = 9;
    std::mt19937 rng(3);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<uint16_t> keys(slots * stride), values(slots * stride);
    for (uint16_t &k : keys) k = f16(normal(rng));
    for (uint16_t &v : values) v = f16(normal(rng));
    const size_t kvHead = 1;
    const float scale = 0.3f;

    for (size_t heads = 1; heads <= 7; heads++) {
        std::vector<float> q(heads * hd), out(heads * hd), totals(heads), scores(4 * count);
        for (float &x : q) x = normal(rng);
        ops::attendF16(q.data(), heads, keys.data() + kvHead * hd, values.data() + kvHead * hd, first, count,
            slots, stride, hd, scale, scores.data(), out.data(), totals.data());

        double worst = 0;
        for (size_t h = 0; h < heads; h++) {
            std::vector<double> s(count);
            double maxScore = -INFINITY, total = 0;
            for (size_t i = 0; i < count; i++) {
                const size_t slot = (first + i) % slots;
                double dot = 0;
                for (size_t j = 0; j < hd; j++) dot += q[h * hd + j] * f32(keys[slot * stride + kvHead * hd + j]);
                s[i] = dot * scale;
                maxScore = std::max(maxScore, s[i]);
            }
            for (size_t i = 0; i < count; i++) total += (s[i] = std::exp(s[i] - maxScore));
            worst = std::max(worst, std::fabs(totals[h] - total) / total);
            for (size_t j = 0; j < hd; j++) {
                double want = 0;
                for (size_t i = 0; i < count; i++) want += s[i] * f32(values[((first + i) % slots) * stride + kvHead * hd + j]);
                worst = std::max(worst, std::fabs(out[h * hd + j] - want) / total);
            }
        }
        CHECK(worst < 1e-5);
    }
}
