#pragma once

#include "json.hpp"

#include <cstdint>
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

    // The next token after `history` (every token so far, for the repetition penalty). `banned` tokens are
    // never chosen.
    int32_t sample(std::span<const float> logits, std::span<const int32_t> history, std::span<const int32_t> banned = {});

    // The distribution sample() draws from, over the whole vocabulary (greedy: all on the argmax).
    std::vector<double> probabilities(std::span<const float> logits, std::span<const int32_t> history,
        std::span<const int32_t> banned = {});

private:
    // Ranks the candidates into order_ / probs_ (best first); returns how many there are.
    size_t distribution(std::span<const float> logits, std::span<const int32_t> history, std::span<const int32_t> banned);
    double uniform(); // [0, 1)

    SamplingParams params_;
    uint64_t state_;
    std::vector<float> scores_, heap_;
    std::vector<int32_t> order_;
    std::vector<double> probs_, weights_;
};

} // namespace pi
