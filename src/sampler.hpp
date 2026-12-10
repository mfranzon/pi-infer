#pragma once

#include "json.hpp"

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

// Next-token choice from logits, as HF transformers' generate() does it with the same settings: the
// repetition penalty over every token so far (prompt included), then temperature, top-k and top-p, then a
// draw from what is left. temperature 0 (or do_sample false in generation_config.json) is greedy: the
// argmax after the penalty. Top-k keeps every token tied with the k-th, as HF does. Draws come from a seeded generator of our own, so a seed gives the same text on
// every machine (HF's draws use torch's generator; the same settings give the same distribution, not the
// same tokens).
namespace pi {

struct SamplingParams {
    float temperature = 1.0f;       // 0: greedy
    int topK = 0;                   // 0: off
    float topP = 1.0f;              // 1: off
    float repetitionPenalty = 1.0f; // 1: off; HF: a seen token's logit is divided by it (multiplied if negative)
    uint64_t seed = 0;

    // The model's defaults: do_sample, temperature, top_k, top_p, repetition_penalty, as HF reads them
    // (absent: HF's own defaults, 1 / 50 / 1 / 1).
    static SamplingParams fromGenerationConfig(const json::Value &config);
};

// eos_token_id from generation_config.json: a number or a list of numbers (empty if absent).
std::vector<int32_t> eosTokens(const json::Value &generationConfig);

class Sampler {
public:
    explicit Sampler(const SamplingParams &params);

    const SamplingParams &params() const { return params_; }

    // How many of the best logits decide a draw: a node of a cluster that sends only its n best (Engine::
    // setLogitCandidates) gives the same draw as one that sends all. Greedy and top-k (up to 60) need the k best, with a
    // few to spare for tokens the caller bans (64 in all, exact up to ties in the k-th logit, which this keeps and a
    // truncated list may not hold); the repetition penalty, a top-p without top-k, and `constrained` (the caller
    // chooses among tokens it is not told of, a JSON grammar) can lift any token: 0, all of them.
    int logitsNeeded(bool constrained = false) const {
        if (constrained || params_.repetitionPenalty != 1.0f) return 0;
        if (params_.temperature == 0.0f || (params_.topK > 0 && params_.topK <= 60)) return 64;
        return 0;
    }

    // The next token after `history` (every token so far, for the repetition penalty). `banned` tokens are
    // never chosen.
    int32_t sample(std::span<const float> logits, std::span<const int32_t> history, std::span<const int32_t> banned = {});

    // As sample(), choosing only tokens that `allowed` accepts: drawn from the distribution restricted to
    // them (drawing again without the refused token, which gives the same law), or, when none of its
    // candidates is allowed, from the distribution of the logits with every refused token removed. Each
    // draw usually asks about a few tokens; the last case asks about the whole vocabulary.
    int32_t sample(std::span<const float> logits, std::span<const int32_t> history, std::span<const int32_t> banned,
        const std::function<bool(int32_t)> &allowed);

    // The distribution sample() draws from, over the whole vocabulary (greedy: all on the argmax).
    std::vector<double> probabilities(std::span<const float> logits, std::span<const int32_t> history,
        std::span<const int32_t> banned = {});

private:
    // Ranks the candidates into order_ / probs_ (best first); returns how many there are.
    size_t distribution(std::span<const float> logits, std::span<const int32_t> history, std::span<const int32_t> banned);
    double uniform(); // [0, 1)
    int32_t draw(size_t n, double total); // from the first n candidates, probs_ summing to `total`

    SamplingParams params_;
    uint64_t state_;
    std::vector<float> scores_, heap_;
    std::vector<int32_t> order_;
    std::vector<double> probs_, weights_;
};

} // namespace pi
