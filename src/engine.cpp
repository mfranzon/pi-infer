#include "engine.hpp"
#include "engine_ops.hpp"
#include "lfm3_engine.hpp"
#include "qwen3_engine.hpp"
#include "qwen4_engine.hpp"
#include "quant.hpp"

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace pi {

int defaultContext(const ModelFile &model, size_t kvBytesPerPosition) {
    const double memory = double(sysconf(_SC_PHYS_PAGES)) * double(sysconf(_SC_PAGESIZE));
    const double budget = memory - double(model.fileSize()) - double(1ull << 30);
    int limit = 32768;
    const json::Value *maxPositions = model.config().find("max_position_embeddings");
    if (maxPositions && maxPositions->isNumber()) limit = int(std::min<int64_t>(limit, maxPositions->asInt()));
    const double fit = kvBytesPerPosition ? budget / double(kvBytesPerPosition) : double(limit);
    const int context = int(std::min(double(limit), std::max(0.0, fit))) / 1024 * 1024;
    return std::max(std::min(1024, limit), context);
}

Engine::Engine(const ModelFile &model, Options options, size_t kvBytesPerPosition)
    : options_(options), pool_(std::max(options.threads, options.prefillThreads)) {
    if (options_.maxContext < 0 || options_.batch <= 0 || options_.threads <= 0 || options_.prefillThreads <= 0)
        throw std::runtime_error("engine: maxContext, batch and thread counts must be positive");
    if (options_.maxContext == 0) options_.maxContext = defaultContext(model, kvBytesPerPosition);
}

std::span<const float> Engine::decode(int32_t token, bool computeLogits) {
    return forward(std::span(&token, 1), computeLogits ? Logits::Last : Logits::None);
}

std::span<const float> Engine::prefill(std::span<const int32_t> tokens, bool computeLogits) {
    std::span<const float> logits;
    for (size_t i = 0; i < tokens.size(); i += size_t(options_.batch)) {
        const size_t n = std::min(tokens.size() - i, size_t(options_.batch));
        const bool last = i + n == tokens.size();
        logits = forward(tokens.subspan(i, n), last && computeLogits ? Logits::Last : Logits::None);
    }
    return logits;
}

std::span<const float> Engine::evaluate(std::span<const int32_t> tokens) { return forward(tokens, Logits::All); }

void Engine::products(std::initializer_list<Product> list, const float *input, size_t n) {
    const std::span<const Product> span(list.begin(), list.size());
    const size_t cols = list.begin()->w->cols;
    if (n == 1) {
        quantizeActivations(std::span(input, cols), quantized_);
        matvec(pool_, span, quantized_, options_.threads);
    } else {
        quantizeActivations(pool_, std::span(input, n * cols), n, quantized_);
        matmul(pool_, span, quantized_, options_.prefillThreads);
    }
}

void Engine::rmsnorms(float *x, const std::vector<float> &weight, size_t n, float eps) {
    for (size_t t = 0; t < n; t++) ops::rmsnorm(x + t * weight.size(), weight.data(), weight.size(), eps);
}

void Engine::swiglu(float *gate, const float *up, size_t n, size_t width) {
    const auto glu = [&](size_t begin, size_t end) {
        for (size_t j = begin; j < end; j++) gate[j] = gate[j] / (1.0f + std::exp(-gate[j])) * up[j];
    };
    if (n == 1) glu(0, width);
    else pool_.parallelFor(n * width, width, glu, options_.prefillThreads);
}

std::unique_ptr<Engine> createEngine(const ModelFile &model, Engine::Options options) {
    const std::string &type = model.config()["model_type"].asString();
    if (type == "lfm3") return std::make_unique<Lfm3Engine>(model, options);
    if (type == "qwen3") return std::make_unique<Qwen3Engine>(model, options);
    if (type == "qwen4_moe") return std::make_unique<Qwen4Engine>(model, options);
    throw std::runtime_error("unsupported model_type " + type);
}

} // namespace pi
