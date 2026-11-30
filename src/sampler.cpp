#include "sampler.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>
#include <stdexcept>

namespace pi {

SamplingParams SamplingParams::fromGenerationConfig(const json::Value &config) {
    SamplingParams p;
    const auto number = [&](const char *key, double fallback) {
        const json::Value *v = config.find(key);
        return v && !v->isNull() ? v->asNumber() : fallback;
    };
    const json::Value *doSample = config.find("do_sample");
    const bool sample = doSample && doSample->isBool() && doSample->asBool();
    p.temperature = sample ? float(number("temperature", 1.0)) : 0.0f;
    p.topK = int(number("top_k", 50));
    p.topP = float(number("top_p", 1.0));
    p.repetitionPenalty = float(number("repetition_penalty", 1.0));
    return p;
}

std::vector<int32_t> eosTokens(const json::Value &generationConfig) {
    const json::Value *v = generationConfig.find("eos_token_id");
    std::vector<int32_t> out;
    if (!v || v->isNull()) return out;
    if (v->isArray())
        for (const json::Value &e : v->asArray()) out.push_back(int32_t(e.asInt()));
    else out.push_back(int32_t(v->asInt()));
    return out;
}

Sampler::Sampler(const SamplingParams &params) : params_(params) {
    if (!(params.temperature >= 0) || params.topK < 0 || !(params.topP > 0 && params.topP <= 1) ||
        !(params.repetitionPenalty > 0))
        throw std::runtime_error("sampler: temperature >= 0, top_k >= 0, 0 < top_p <= 1, repetition_penalty > 0");
    state_ = params.seed;
}

// splitmix64: small, fast, and the same everywhere.
double Sampler::uniform() {
    uint64_t z = (state_ += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return double(z >> 11) * 0x1.0p-53;
}

size_t Sampler::distribution(std::span<const float> logits, std::span<const int32_t> history, std::span<const int32_t> banned) {
    const size_t vocab = logits.size();
    if (vocab == 0) throw std::runtime_error("sampler: no logits");
    scores_.assign(logits.begin(), logits.end());
    if (params_.repetitionPenalty != 1.0f) {
        // HF gathers the scores of the tokens in the sequence, then scatters the penalized values back: a
        // token seen many times is penalized once.
        for (int32_t t : history) {
            if (t < 0 || size_t(t) >= vocab) throw std::runtime_error("sampler: token out of range");
            const float s = logits[size_t(t)];
            scores_[size_t(t)] = s < 0 ? s * params_.repetitionPenalty : s / params_.repetitionPenalty;
        }
    }
    for (int32_t t : banned)
        if (t >= 0 && size_t(t) < vocab) scores_[size_t(t)] = -INFINITY;
    if (params_.temperature == 0.0f) {
        order_.assign(1, int32_t(std::max_element(scores_.begin(), scores_.end()) - scores_.begin()));
        probs_.assign(1, 1.0);
        return 1;
    }

    // candidates: the top k (and every tie of the k-th, as HF keeps them), or every token
    order_.clear();
    if (params_.topK > 0 && size_t(params_.topK) < vocab) {
        // the k-th largest score: a min-heap of the k best, one pass
        heap_.assign(scores_.begin(), scores_.begin() + params_.topK);
        std::make_heap(heap_.begin(), heap_.end(), std::greater<>());
        for (size_t i = size_t(params_.topK); i < vocab; i++)
            if (scores_[i] > heap_.front()) {
                std::pop_heap(heap_.begin(), heap_.end(), std::greater<>());
                heap_.back() = scores_[i];
                std::push_heap(heap_.begin(), heap_.end(), std::greater<>());
            }
        const float kth = heap_.front();
        for (size_t i = 0; i < vocab; i++)
            if (scores_[i] >= kth) order_.push_back(int32_t(i));
    } else {
        order_.resize(vocab);
        std::iota(order_.begin(), order_.end(), 0);
    }

    // softmax over the candidates at the temperature
    float top = -INFINITY;
    for (int32_t t : order_) top = std::max(top, scores_[size_t(t)]);
    const double inv = 1.0 / params_.temperature;
    const auto weight = [&](int32_t t) { return std::exp((double(scores_[size_t(t)]) - top) * inv); };
    weights_.resize(order_.size());
    double total = 0;
    for (size_t i = 0; i < order_.size(); i++) total += (weights_[i] = weight(order_[i]));

    // Top-p (HF): drop the low tail whose cumulative probability, counted from the least likely, is
    // <= 1 - top_p, always keeping the best token. Tokens at or below (1 - top_p) / n are such a tail all by
    // themselves (n of them at most), so they go without being ranked: only the rest is sorted.
    double tail = 0;
    const double cut = 1.0 - double(params_.topP);
    if (params_.topP < 1.0f) {
        const double small = cut / double(order_.size());
        size_t kept = 0;
        for (size_t i = 0; i < order_.size(); i++) {
            const double p = weights_[i] / total;
            if (p <= small) tail += p;
            else order_[kept++] = order_[i];
        }
        order_.resize(kept);
    }
    // ties: the lower id ranks first. (Which tokens of a tie top-p keeps is unspecified in HF: torch's sort.)
    std::sort(order_.begin(), order_.end(), [&](int32_t a, int32_t b) {
        return scores_[size_t(a)] > scores_[size_t(b)] || (scores_[size_t(a)] == scores_[size_t(b)] && a < b);
    });
    size_t n = order_.size();
    probs_.resize(n);
    for (size_t i = 0; i < n; i++) probs_[i] = weight(order_[i]) / total;
    if (params_.topP < 1.0f) {
        while (n > 1 && tail + probs_[n - 1] <= cut) tail += probs_[--n];
        double kept = 0;
        for (size_t i = 0; i < n; i++) kept += probs_[i];
        for (size_t i = 0; i < n; i++) probs_[i] /= kept;
    }
    return n;
}

std::vector<double> Sampler::probabilities(std::span<const float> logits, std::span<const int32_t> history,
    std::span<const int32_t> banned) {
    const size_t n = distribution(logits, history, banned);
    std::vector<double> out(logits.size(), 0.0);
    for (size_t i = 0; i < n; i++) out[size_t(order_[i])] = probs_[i];
    return out;
}

int32_t Sampler::draw(size_t n, double total) {
    double u = uniform() * total;
    size_t last = 0;
    for (size_t i = 0; i < n; i++) {
        if (probs_[i] <= 0) continue;
        if (u < probs_[i]) return order_[i];
        u -= probs_[i];
        last = i;
    }
    return order_[last]; // rounding left u just past the end
}

int32_t Sampler::sample(std::span<const float> logits, std::span<const int32_t> history, std::span<const int32_t> banned) {
    return draw(distribution(logits, history, banned), 1.0);
}

int32_t Sampler::sample(std::span<const float> logits, std::span<const int32_t> history, std::span<const int32_t> banned,
    const std::function<bool(int32_t)> &allowed) {
    size_t n = distribution(logits, history, banned);
    // a few draws, each without the tokens refused so far
    double total = 1.0;
    for (int tries = 0; tries < 8 && total > 1e-9; tries++) {
        const int32_t t = draw(n, total);
        if (allowed(t)) return t;
        const size_t i = size_t(std::find(order_.begin(), order_.begin() + ptrdiff_t(n), t) - order_.begin());
        total -= probs_[i];
        probs_[i] = 0;
    }
    // then every candidate at once
    total = 0;
    for (size_t i = 0; i < n; i++) {
        if (probs_[i] > 0 && !allowed(order_[i])) probs_[i] = 0;
        total += probs_[i];
    }
    if (total > 0) return draw(n, total);
    // none of them: the whole vocabulary
    std::vector<int32_t> refused(banned.begin(), banned.end());
    for (size_t t = 0; t < logits.size(); t++)
        if (!allowed(int32_t(t))) refused.push_back(int32_t(t));
    if (refused.size() >= logits.size()) throw std::runtime_error("sampler: no token is allowed");
    return draw(distribution(logits, history, refused), 1.0);
}

} // namespace pi
