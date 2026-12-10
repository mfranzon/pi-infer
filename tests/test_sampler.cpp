#include "sampler.hpp"
#include "test.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <numeric>
#include <random>
#include <sstream>

using namespace pi;

static SamplingParams params(float temperature, int topK, float topP, float penalty, uint64_t seed = 1) {
    SamplingParams p;
    p.temperature = temperature, p.topK = topK, p.topP = topP, p.repetitionPenalty = penalty, p.seed = seed;
    return p;
}

TEST(sampler_generation_config) {
    const SamplingParams p = SamplingParams::fromGenerationConfig(json::parse(
        R"({"do_sample": true, "eos_token_id": [124900], "repetition_penalty": 1.1, "temperature": 0.1, "top_k": 50})"));
    CHECK(p.temperature == 0.1f && p.topK == 50 && p.topP == 1.0f && p.repetitionPenalty == 1.1f);
    CHECK(SamplingParams::fromGenerationConfig(json::parse(R"({"temperature": 0.7})")).temperature == 0.0f); // greedy
    CHECK(eosTokens(json::parse(R"({"eos_token_id": [7, 9]})")) == std::vector<int32_t>({7, 9}));
    CHECK(eosTokens(json::parse(R"({"eos_token_id": 3})")) == std::vector<int32_t>({3}));
    CHECK(eosTokens(json::parse("{}")).empty());
    CHECK_THROWS(Sampler(params(-1, 0, 1, 1)));
    CHECK_THROWS(Sampler(params(1, 0, 0, 1)));
}

TEST(sampler_greedy_and_penalty) {
    Sampler greedy(params(0, 0, 1, 1));
    const std::vector<float> logits = {1.0f, 3.0f, 2.9f, -1.0f};
    CHECK(greedy.sample(logits, {}) == 1);
    // penalty 2: token 1 (3.0) becomes 1.5, so token 2 wins; seen twice it is still penalized once
    Sampler penalized(params(0, 0, 1, 2));
    const std::vector<int32_t> history = {1, 1};
    CHECK(penalized.sample(logits, history) == 2);
    // a negative logit is multiplied: -1 * 2 = -2, never raised
    const std::vector<float> negative = {-1.0f, -1.5f};
    const std::vector<int32_t> seen0 = {0};
    CHECK(penalized.sample(negative, seen0) == 1);
    // banned tokens are never chosen, greedy or not
    const std::vector<int32_t> ban1 = {1};
    CHECK(greedy.sample(logits, {}, ban1) == 2);
    Sampler hot(params(5, 0, 1, 1));
    for (int i = 0; i < 200; i++) CHECK(hot.sample(logits, {}, ban1) != 1);
    CHECK(hot.probabilities(logits, {}, ban1)[1] == 0);
}

static std::map<int32_t, double> frequencies(Sampler &s, const std::vector<float> &logits, int draws) {
    std::map<int32_t, double> f;
    for (int i = 0; i < draws; i++) f[s.sample(logits, {})] += 1.0 / draws;
    return f;
}

TEST(sampler_distribution) {
    const std::vector<float> logits = {0.0f, std::log(2.0f), std::log(3.0f), std::log(4.0f)}; // p = 0.1 .. 0.4
    Sampler all(params(1, 0, 1, 1));
    std::map<int32_t, double> f = frequencies(all, logits, 100000);
    for (int32_t t = 0; t < 4; t++) CHECK(std::fabs(f[t] - 0.1 * (t + 1)) < 0.006);

    // top-k 2: tokens 3 and 2, renormalized to 4/7 and 3/7
    Sampler topK(params(1, 2, 1, 1));
    f = frequencies(topK, logits, 100000);
    CHECK(f.size() == 2 && std::fabs(f[3] - 4.0 / 7) < 0.006 && std::fabs(f[2] - 3.0 / 7) < 0.006);

    // top-p 0.65: the tail 0.1 + 0.2 = 0.3 <= 0.35 goes, 0.6 > 0.35 stays: tokens 3 and 2
    Sampler topP(params(1, 0, 0.65f, 1));
    f = frequencies(topP, logits, 20000);
    CHECK(f.size() == 2 && f.count(3) && f.count(2));
    // top-p 0.3: only the best token survives
    Sampler tiny(params(1, 0, 0.3f, 1));
    CHECK(frequencies(tiny, logits, 1000).size() == 1);

    // temperature 0.5 squares the odds: p ~ 1, 4, 9, 16 (/30)
    Sampler cold(params(0.5f, 0, 1, 1));
    f = frequencies(cold, logits, 100000);
    CHECK(std::fabs(f[3] - 16.0 / 30) < 0.006 && std::fabs(f[0] - 1.0 / 30) < 0.003);
}

TEST(sampler_seeded) {
    std::vector<float> logits(1000);
    for (size_t i = 0; i < logits.size(); i++) logits[i] = float(i % 17) * 0.1f;
    Sampler a(params(1, 40, 0.9f, 1.1f, 42)), b(params(1, 40, 0.9f, 1.1f, 42)), c(params(1, 40, 0.9f, 1.1f, 43));
    std::vector<int32_t> ha, hb, hc;
    for (int i = 0; i < 50; i++) {
        ha.push_back(a.sample(logits, ha));
        hb.push_back(b.sample(logits, hb));
        hc.push_back(c.sample(logits, hc));
    }
    CHECK(ha == hb && ha != hc);
}

// Against HF transformers' logits processors (tests/data/sampler.json, tools/gen-sampler-fixtures.py).
TEST(sampler_matches_hf) {
    std::ifstream in("tests/data/sampler.json");
    std::stringstream text;
    text << in.rdbuf();
    const json::Value fixtures = json::parse(text.str());
    size_t cases = 0;
    for (const json::Value &c : fixtures["cases"].asArray()) {
        Sampler s(params(float(c["temperature"].asNumber()), int(c["top_k"].asInt()), float(c["top_p"].asNumber()),
            float(c["repetition_penalty"].asNumber())));
        std::vector<float> logits;
        for (const json::Value &v : c["logits"].asArray()) logits.push_back(float(v.asNumber()));
        std::vector<int32_t> history;
        for (const json::Value &v : c["history"].asArray()) history.push_back(int32_t(v.asInt()));
        const std::vector<double> got = s.probabilities(logits, history);
        const json::Value::Array &want = c["probs"].asArray();
        CHECK(got.size() == want.size());
        for (size_t i = 0; i < got.size(); i++) {
            const double w = want[i].asNumber();
            CHECK((w == 0) == (got[i] == 0)); // the same candidates survive
            CHECK(std::fabs(got[i] - w) <= 1e-5 * std::max(w, 1e-3));
        }
        cases++;
    }
    CHECK(cases == 18);
}

TEST(sampler_allowed) {
    const std::vector<float> logits = {0.0f, std::log(2.0f), std::log(3.0f), std::log(4.0f)}; // p = 0.1 .. 0.4
    const auto even = [](int32_t t) { return t % 2 == 0; };
    // the distribution restricted to the allowed tokens: 0.1 and 0.3 become 0.25 and 0.75
    Sampler all(params(1, 0, 1, 1));
    std::map<int32_t, double> f;
    const int draws = 100000;
    for (int i = 0; i < draws; i++) f[all.sample(logits, {}, {}, even)] += 1.0 / draws;
    CHECK(f.size() == 2 && std::fabs(f[0] - 0.25) < 0.006 && std::fabs(f[2] - 0.75) < 0.006);
    // no candidate allowed: greedy and top-k take the best allowed token of the logits
    Sampler greedy(params(0, 0, 1, 1)), top1(params(1, 1, 1, 1));
    CHECK(greedy.sample(logits, {}, {}, even) == 2);
    CHECK(top1.sample(logits, {}, {}, even) == 2);
    const std::vector<int32_t> ban2 = {2};
    CHECK(top1.sample(logits, {}, ban2, even) == 0);
    CHECK_THROWS(top1.sample(logits, {}, ban2, [](int32_t t) { return t == 2; }));
}

// A cluster's head sends rank 0 only each node's best 64 logits (the rest -inf), when Sampler::logitsNeeded says that
// is enough: the draws are then the same as from all the logits, for greedy and top-k sampling, with banned tokens.
TEST(sampler_truncated_logits_are_exact) {
    std::mt19937 rng(11);
    std::normal_distribution<float> normal(0.0f, 3.0f);
    const size_t vocab = 4000, nodes = 4, slice = vocab / nodes;
    for (int trial = 0; trial < 200; trial++) {
        std::vector<float> full(vocab);
        for (float &v : full) v = normal(rng);
        std::vector<float> cut(vocab, -INFINITY);
        for (size_t n = 0; n < nodes; n++) {
            std::vector<size_t> ids(slice);
            std::iota(ids.begin(), ids.end(), n * slice);
            std::partial_sort(ids.begin(), ids.begin() + 64, ids.end(), [&](size_t a, size_t b) { return full[a] > full[b]; });
            for (size_t i = 0; i < 64; i++) cut[ids[i]] = full[ids[i]];
        }
        const int32_t banned[] = {int32_t(std::max_element(full.begin(), full.end()) - full.begin())};
        for (const SamplingParams &p : {params(0.0f, 0, 1.0f, 1.0f, 1), params(1.0f, 20, 0.95f, 1.0f, 5), params(0.7f, 60, 1.0f, 1.0f, 9)}) {
            Sampler a(p), b(p);
            CHECK(a.logitsNeeded() == 64);
            CHECK(a.sample(full, {}, banned) == b.sample(cut, {}, banned));
        }
    }
    CHECK(Sampler(params(1.0f, 0, 0.95f, 1.0f, 1)).logitsNeeded() == 0); // top-p alone: the whole tail counts
    CHECK(Sampler(params(1.0f, 20, 1.0f, 1.1f, 1)).logitsNeeded() == 0); // a repetition penalty can lift any token
    CHECK(Sampler(params(1.0f, 20, 1.0f, 1.0f, 1)).logitsNeeded(true) == 0); // a grammar chooses among all
    CHECK(Sampler(params(1.0f, 100, 1.0f, 1.0f, 1)).logitsNeeded() == 0);
}
