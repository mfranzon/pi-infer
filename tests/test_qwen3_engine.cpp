#include "qwen3.hpp"
#include "qwen3_engine.hpp"
#include "quant.hpp"
#include "test.hpp"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <random>

using namespace pi;

// A tiny random Qwen3 (GQA 4:2, q8 matrices, a vocabulary of 96 ids).
static const char *kTinyConfig = R"({
  "model_type": "qwen3", "vocab_size": 96, "hidden_size": 64, "intermediate_size": 128,
  "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32,
  "rms_norm_eps": 1e-06, "rope_theta": 1000000, "rope_scaling": null, "hidden_act": "silu",
  "attention_bias": false, "use_sliding_window": false, "tie_word_embeddings": true,
  "max_position_embeddings": 128
})";

static std::string writeTinyModel() {
    const std::string path = (std::filesystem::temp_directory_path() / "pi-infer-tiny-qwen3.pim").string();
    const Qwen3Config c = Qwen3Config::fromJson(json::parse(kTinyConfig));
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
    const auto vector = [&](const std::string &name, uint64_t n, float sigma, float mean) {
        const std::vector<float> v = random(n, sigma, mean);
        plans.push_back({name, DType::F32, {n}, [v](uint8_t *dst) { std::memcpy(dst, v.data(), v.size() * 4); }});
    };
    matrix("model.embed_tokens.weight", c.vocabSize, d, 1.0f);
    vector("model.norm.weight", d, 0.1f, 1.0f);
    for (int i = 0; i < c.numLayers; i++) {
        const std::string p = "model.layers." + std::to_string(i) + ".";
        vector(p + "input_layernorm.weight", d, 0.1f, 1.0f);
        vector(p + "post_attention_layernorm.weight", d, 0.1f, 1.0f);
        matrix(p + "self_attn.q_proj.weight", qDim, d, 0.1f);
        matrix(p + "self_attn.k_proj.weight", kvDim, d, 0.1f);
        matrix(p + "self_attn.v_proj.weight", kvDim, d, 0.1f);
        matrix(p + "self_attn.o_proj.weight", d, qDim, 0.1f);
        vector(p + "self_attn.q_norm.weight", hd, 0.1f, 1.0f);
        vector(p + "self_attn.k_norm.weight", hd, 0.1f, 1.0f);
        matrix(p + "mlp.gate_proj.weight", ff, d, 0.1f);
        matrix(p + "mlp.up_proj.weight", ff, d, 0.1f);
        matrix(p + "mlp.down_proj.weight", d, ff, 0.1f);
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

TEST(qwen3_engine_matches_reference_and_batches) {
    const std::string path = writeTinyModel();
    {
        const ModelFile model(path);
        Engine::Options options;
        options.maxContext = 32, options.batch = 4;
        const std::unique_ptr<Engine> single = createEngine(model, options);
        Qwen3Engine batched(model, options);
        CHECK(dynamic_cast<Qwen3Engine *>(single.get()) != nullptr);
        CHECK(single->vocabSize() == 96 && single->kvBytesPerPosition() == 2 * 2 * 2 * 32 * 2);
        const std::vector<int32_t> ids = tokens(23);
        const size_t vocab = 96;

        // decode token by token against the f32 reference through the same int8 kernels: what differs is
        // the f16 KV cache and the NEON f32 arithmetic
        Qwen3Reference reference(model);
        reference.useKernels = true;
        std::vector<float> expected;
        double worstReference = 0;
        for (int32_t t : ids) {
            const std::span<const float> l = single->decode(t);
            expected.insert(expected.end(), l.begin(), l.end());
            const std::vector<float> r = reference.forward(t);
            worstReference = std::max(worstReference, relativeError(r, l));
        }
        // 0.8%: an f16 rounding can move an activation across an int8 step (1/127 of its row's largest).
        // A wrong head mapping, a missing norm or RoPE, a shifted cache are 20-50%.
        CHECK(worstReference < 2e-2);

        // evaluate, batch by batch, against decode
        double worst = 0;
        for (size_t i = 0; i < ids.size(); i += 4) {
            const size_t n = std::min<size_t>(4, ids.size() - i);
            const std::span<const float> l = batched.evaluate(std::span(ids).subspan(i, n));
            CHECK(l.size() == n * vocab);
            worst = std::max(worst, relativeError(std::span(expected).subspan(i * vocab, n * vocab), l));
        }
        CHECK(worst < 1e-4);
        CHECK(batched.position() == 23 && single->position() == 23);

        // prefill, then decode on top of the cache it wrote
        batched.reset();
        const std::span<const float> last = batched.prefill(std::span(ids).first(22));
        CHECK(relativeError(std::span(expected).subspan(21 * vocab, vocab), last) < 1e-4);
        CHECK(relativeError(std::span(expected).subspan(22 * vocab, vocab), batched.decode(ids[22])) < 1e-4);

        // a batch larger than Options::batch is refused; prefill splits it
        batched.reset();
        CHECK_THROWS(batched.evaluate(std::span(ids).first(5)));
        CHECK(batched.prefill(std::span(ids).first(5), false).empty() && batched.position() == 5);

        // the cache holds maxContext positions
        options.maxContext = 8;
        Qwen3Engine small(model, options);
        small.prefill(std::span(ids).first(8), false);
        CHECK_THROWS(small.decode(ids[8]));

        // maxContext 0: fitted to memory, within the model's 128 positions
        options.maxContext = 0;
        CHECK(Qwen3Engine(model, options).maxContext() == 128);
    }
    std::filesystem::remove(path);
}

TEST(qwen3_engine_checkpoint) {
    const std::string path = writeTinyModel();
    {
        const ModelFile model(path);
        Engine::Options options;
        options.maxContext = 64, options.batch = 4;
        Qwen3Engine engine(model, options), fresh(model, options);
        const std::vector<int32_t> a = tokens(9), b = {5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, c = {40, 41, 42};

        engine.prefill(a, false);
        const Engine::Checkpoint at9 = engine.checkpoint();
        engine.prefill(b, false);
        engine.restore(at9);
        CHECK(engine.position() == 9);
        const std::span<const float> got = engine.prefill(c);
        const std::vector<float> resumed(got.begin(), got.end());

        fresh.prefill(a, false);
        const std::span<const float> want = fresh.prefill(c);
        CHECK(resumed == std::vector<float>(want.begin(), want.end())); // the same arithmetic: identical

        fresh.reset();
        CHECK_THROWS(fresh.restore(at9));
    }
    std::filesystem::remove(path);
}
