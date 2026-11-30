#include "lfm3_engine.hpp"
#include "quant.hpp"
#include "test.hpp"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <random>

using namespace pi;

// A tiny random LFM3 with every layer type, q8 matrices; the window (5) is crossed several times by the
// test sequences, and batches of 4 make the sliding ring wrap inside a batch.
static const char *kTinyConfig = R"({
  "model_type": "lfm3", "vocab_size": 96, "hidden_size": 64, "intermediate_size": 128,
  "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
  "conv_L_cache": 3, "conv_bias": false, "norm_eps": 1e-05, "sliding_window": 5,
  "use_sandwich_norm": true, "tie_word_embeddings": true,
  "layer_types": ["conv", "sliding_attention", "full_attention", "conv"],
  "rope_parameters": {
    "full_attention": {"partial_rotary_factor": 0.5, "rope_theta": 1000000.0, "rope_type": "default"},
    "sliding_attention": {"rope_theta": 10000, "rope_type": "default"}}
})";

static std::string writeTinyModel() {
    const std::string path = (std::filesystem::temp_directory_path() / "pi-infer-tiny-lfm3.pim").string();
    const Lfm3Config c = Lfm3Config::fromJson(json::parse(kTinyConfig));
    const uint64_t d = c.hiddenSize, ff = c.intermediateSize, hd = c.headDim;
    const uint64_t qDim = c.numHeads * hd, kvDim = c.numKvHeads * hd;
    std::vector<TensorPlan> plans;
    uint32_t seed = 1;
    const auto random = [&](size_t n, float sigma, float mean) {
        std::mt19937 rng(seed++);
        std::normal_distribution<float> normal(mean, sigma);
        std::vector<float> v(n);
        for (float &x : v) x = normal(rng);
        return v;
    };
    const auto matrix = [&](const std::string &name, uint64_t rows, uint64_t cols, float sigma) {
        const std::vector<float> w = random(rows * cols, sigma, 0.0f);
        plans.push_back({name, DType::Q8, {rows, cols},
            [w, rows, cols](uint8_t *dst) { quantizeMatrix(w.data(), rows, cols, DType::Q8, dst); }});
    };
    const auto vector = [&](const std::string &name, std::vector<uint64_t> shape, float sigma, float mean) {
        uint64_t n = 1;
        for (uint64_t s : shape) n *= s;
        const std::vector<float> v = random(n, sigma, mean);
        plans.push_back({name, DType::F32, shape, [v](uint8_t *dst) { std::memcpy(dst, v.data(), v.size() * 4); }});
    };
    matrix("model.embed_tokens.weight", c.vocabSize, d, 1.0f);
    vector("model.embedding_norm.weight", {d}, 0.1f, 1.0f);
    for (int i = 0; i < c.numLayers; i++) {
        const std::string p = "model.layers." + std::to_string(i) + ".";
        for (const char *norm : {"operator_norm", "post_operator_norm", "ffn_norm", "post_ffn_norm"})
            vector(p + norm + ".weight", {d}, 0.1f, 1.0f);
        matrix(p + "feed_forward.w1.weight", ff, d, 0.1f);
        matrix(p + "feed_forward.w2.weight", d, ff, 0.1f);
        matrix(p + "feed_forward.w3.weight", ff, d, 0.1f);
        if (c.layerTypes[i] == Lfm3LayerType::Conv) {
            matrix(p + "conv.in_proj.weight", 3 * d, d, 0.1f);
            matrix(p + "conv.out_proj.weight", d, d, 0.1f);
            vector(p + "conv.conv.weight", {d, 1, uint64_t(c.convKernel)}, 0.5f, 0.0f);
        } else {
            matrix(p + "self_attn.q_proj.weight", qDim, d, 0.1f);
            matrix(p + "self_attn.k_proj.weight", kvDim, d, 0.1f);
            matrix(p + "self_attn.v_proj.weight", kvDim, d, 0.1f);
            matrix(p + "self_attn.o_proj.weight", d, qDim, 0.1f);
            vector(p + "self_attn.gate_proj.weight", {uint64_t(c.numHeads), d}, 0.1f, 0.0f);
            vector(p + "self_attn.q_norm.weight", {hd}, 0.1f, 1.0f);
            vector(p + "self_attn.k_norm.weight", {hd}, 0.1f, 1.0f);
        }
    }
    writeModelFile(path, {{"config.json", kTinyConfig}}, plans);
    return path;
}

static std::vector<int32_t> tokens(size_t n) {
    std::vector<int32_t> t(n);
    for (size_t i = 0; i < n; i++) t[i] = int32_t(i * 37 % 96);
    return t;
}

// Largest |a - b| relative to the largest |a|.
static double relativeError(std::span<const float> a, std::span<const float> b) {
    double diff = 0, scale = 0;
    for (size_t i = 0; i < a.size(); i++) diff = std::max(diff, double(std::fabs(a[i] - b[i]))), scale = std::max(scale, double(std::fabs(a[i])));
    return diff / scale;
}

TEST(lfm3_engine_batches_match_single_tokens) {
    const std::string path = writeTinyModel();
    {
        const ModelFile model(path);
        Lfm3Engine::Options options;
        options.maxContext = 64, options.batch = 4;
        Lfm3Engine single(model, options), batched(model, options);
        const std::vector<int32_t> ids = tokens(23);
        const size_t vocab = 96;

        // evaluate, batch by batch, against decode token by token
        std::vector<float> expected;
        for (int32_t t : ids) {
            const std::span<const float> l = single.decode(t);
            expected.insert(expected.end(), l.begin(), l.end());
        }
        double worst = 0;
        for (size_t i = 0; i < ids.size(); i += 4) {
            const size_t n = std::min<size_t>(4, ids.size() - i);
            const std::span<const float> l = batched.evaluate(std::span(ids).subspan(i, n));
            CHECK(l.size() == n * vocab);
            worst = std::max(worst, relativeError(std::span(expected).subspan(i * vocab, n * vocab), l));
        }
        CHECK(worst < 1e-4);
        CHECK(batched.position() == 23 && single.position() == 23);

        // prefill, then decode on top of the cache it wrote
        batched.reset();
        const std::span<const float> last = batched.prefill(std::span(ids).first(22));
        CHECK(relativeError(std::span(expected).subspan(21 * vocab, vocab), last) < 1e-4);
        CHECK(relativeError(std::span(expected).subspan(22 * vocab, vocab), batched.decode(ids[22])) < 1e-4);

        // a batch larger than Options::batch is refused; prefill splits it
        batched.reset();
        CHECK_THROWS(batched.evaluate(std::span(ids).first(5)));
        CHECK(batched.prefill(std::span(ids).first(5), false).empty() && batched.position() == 5);

        // the full layer's cache holds maxContext positions
        options.maxContext = 8;
        Lfm3Engine small(model, options);
        small.prefill(std::span(ids).first(8), false);
        CHECK_THROWS(small.decode(ids[8]));
    }
    std::filesystem::remove(path);
}

TEST(lfm3_engine_checkpoint) {
    const std::string path = writeTinyModel();
    {
        const ModelFile model(path);
        Lfm3Engine::Options options;
        options.maxContext = 64, options.batch = 4;
        Lfm3Engine engine(model, options), fresh(model, options);
        const std::vector<int32_t> a = tokens(9), b = {5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, c = {40, 41, 42};

        engine.prefill(a, false);
        const Lfm3Engine::Checkpoint at9 = engine.checkpoint();
        engine.prefill(b, false); // past the window (5) and the ring (8 slots): overwrites what a left
        engine.restore(at9);
        CHECK(engine.position() == 9);
        const std::span<const float> got = engine.prefill(c);
        const std::vector<float> resumed(got.begin(), got.end());

        fresh.prefill(a, false);
        const std::span<const float> want = fresh.prefill(c);
        CHECK(resumed == std::vector<float>(want.begin(), want.end())); // the same arithmetic: identical

        // a checkpoint ahead of the sequence is refused
        fresh.reset();
        CHECK_THROWS(fresh.restore(at9));
    }
    std::filesystem::remove(path);
}
