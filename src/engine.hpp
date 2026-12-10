#pragma once

#include "kernels.hpp"
#include "model_file.hpp"
#include "thread_pool.hpp"

#include <cstdint>
#include <initializer_list>
#include <memory>
#include <span>
#include <vector>

// The fast forward pass behind the tools that generate or score text: the matrices in q4 / q8 through the
// kernels of src/kernels.hpp, everything else in f32 NEON code over buffers allocated once. One engine
// holds one sequence. Implemented per model (Lfm3Engine, Qwen3Engine); createEngine picks by config.json's
// model_type.
//
// A forward pass takes a batch of up to `batch` consecutive tokens. Decode is a batch of one, through the
// memory-bound matvec kernels on `threads` threads; prefill feeds the prompt in batches through the
// compute-bound matmul kernels on `prefillThreads` threads, every weight block read once per batch.
namespace pi {

class Engine {
public:
    struct Options {
        int maxContext = 0;     // positions; 0: fitted to the machine's memory (defaultContext)
        int threads = 3;        // decode is bandwidth-bound: 3 threads beat 4 on a Pi 5 (docs/PLAN.md, 5.3)
        int prefillThreads = 4; // prefill is compute-bound: every core helps
        int batch = 64;         // prompt tokens per forward pass
    };

    // The sequence state at a position, to come back to after feeding more tokens: what later tokens
    // overwrite is copied; attention entries before the position never are, so they are not. restore()
    // takes a checkpoint of this engine's current sequence, at or before the current position (reset()
    // drops it).
    struct Checkpoint {
        int position = -1;
        std::vector<std::vector<float>> conv;            // LFM3's conv layers
        std::vector<std::vector<uint16_t>> keys, values; // LFM3's sliding layers
    };

    virtual ~Engine() = default;

    int position() const { return position_; }
    const Options &options() const { return options_; }
    int maxContext() const { return options_.maxContext; }
    // Logits per token: the embedding's rows, which can be more than the tokenizer's ids (padding).
    virtual int vocabSize() const = 0;
    virtual void reset() = 0;

    // Feeds `token` at the next position. Returns the logits for the following token (valid until the
    // next call), or an empty span when computeLogits is false.
    std::span<const float> decode(int32_t token, bool computeLogits = true);

    // Feeds `tokens` at the next positions, in batches. Returns the logits after the last one, as decode.
    std::span<const float> prefill(std::span<const int32_t> tokens, bool computeLogits = true);

    // One batch (at most Options::batch tokens) that returns the logits after every token:
    // [tokens.size(), vocab], valid until the next call. For scoring text.
    std::span<const float> evaluate(std::span<const int32_t> tokens);

    virtual Checkpoint checkpoint() const = 0;
    virtual void restore(const Checkpoint &checkpoint) = 0;

    // A model spread over nodes (Qwen4Engine on a cluster) returns only each node's best `n` logits to the caller
    // (the rest -inf; 0: all). The sampling code says how many it needs (Sampler::logitsNeeded); one node ignores it.
    virtual void setLogitCandidates(int n) { (void)n; }

    // KV cache bytes per position (the part that grows with the context).
    virtual size_t kvBytesPerPosition() const = 0;

protected:
    enum class Logits { None, Last, All };

    // Validates the options and resolves maxContext 0 to defaultContext(model, kvBytesPerPosition).
    Engine(const ModelFile &model, Options options, size_t kvBytesPerPosition);

    virtual std::span<const float> forward(std::span<const int32_t> tokens, Logits logits) = 0;

    // The products of `input` ([n, cols]) with each matrix, into [n, rows] outputs.
    void products(std::initializer_list<Product> list, const float *input, size_t n);
    // RMSNorm of n rows of weight.size() each.
    void rmsnorms(float *x, const std::vector<float> &weight, size_t n, float eps);
    // gate = silu(gate) * up over n rows of `width`.
    void swiglu(float *gate, const float *up, size_t n, size_t width);
    int threadsFor(size_t n) const { return n == 1 ? options_.threads : options_.prefillThreads; }

    Options options_;
    ThreadPool pool_;
    int position_ = 0;
    QuantizedActivations quantized_;
};

std::unique_ptr<Engine> createEngine(const ModelFile &model, Engine::Options options = {});

// The context that fits the machine: physical memory less the model file and 1 GiB (the system, the
// other buffers), divided by the KV cache's bytes per position, in multiples of 1024 from 1024 up to the
// model's max_position_embeddings and 32768.
int defaultContext(const ModelFile &model, size_t kvBytesPerPosition);

} // namespace pi
