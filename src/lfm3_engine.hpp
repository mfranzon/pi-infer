#pragma once

#include "kernels.hpp"
#include "lfm3.hpp"
#include "thread_pool.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

// The fast LFM3 forward pass: the same model as Lfm3Reference (src/lfm3.hpp), with the matrices in q4 / q8
// through the kernels of src/kernels.hpp and everything else in f32 NEON code over buffers allocated once.
//
// One forward pass takes a batch of up to `batch` consecutive tokens. Decode is a batch of one, through
// the memory-bound matvec kernels on `threads` threads; prefill feeds the prompt in batches through the
// compute-bound matmul kernels on `prefillThreads` threads, every weight block read once per batch.
//
// State per sequence:
//   attention layers: keys and values in f16, [slot, kvHeads * headDim], position p in slot p % slots.
//     Full layers have a slot per position up to maxContext. Sliding layers keep a ring of
//     window + batch - 1 slots: a batch writes all its keys before attending, and the first token of the
//     batch must still find its whole window. Memory is reserved up front but only touched as the
//     sequence grows.
//   conv layers: the last kernel - 1 inputs of the depthwise convolution, a ring indexed by position.
namespace pi {

class Lfm3Engine {
public:
    struct Options {
        int maxContext = 32768;
        int threads = 3;        // decode is bandwidth-bound: 3 threads beat 4 on a Pi 5 (docs/PLAN.md, 5.3)
        int prefillThreads = 4; // prefill is compute-bound: every core helps
        int batch = 64;         // prompt tokens per forward pass
    };

    Lfm3Engine(const ModelFile &model, Options options);
    explicit Lfm3Engine(const ModelFile &model) : Lfm3Engine(model, Options{}) {}

    const Lfm3Config &config() const { return config_; }
    int position() const { return position_; }
    int maxContext() const { return options_.maxContext; }
    void reset();

    // Feeds `token` at the next position. Returns the logits for the following token (valid until the
    // next call), or an empty span when computeLogits is false.
    std::span<const float> decode(int32_t token, bool computeLogits = true);

    // Feeds `tokens` at the next positions, in batches. Returns the logits after the last one, as decode.
    std::span<const float> prefill(std::span<const int32_t> tokens, bool computeLogits = true);

    // One batch (at most Options::batch tokens) that returns the logits after every token:
    // [tokens.size(), vocab], valid until the next call. For scoring text.
    std::span<const float> evaluate(std::span<const int32_t> tokens);

    // The sequence state at a position, to come back to after feeding more tokens: what later tokens
    // overwrite (the conv layers' last inputs, the sliding layers' rings) is copied, ~4 MB for LFM3-1.7B;
    // full-attention entries before the position are never overwritten, so they are not. restore() takes
    // a checkpoint of this engine's current sequence, at or before the current position (reset() drops it).
    struct Checkpoint {
        int position = -1;
        std::vector<std::vector<float>> conv;
        std::vector<std::vector<uint16_t>> keys, values; // sliding layers
    };
    Checkpoint checkpoint() const;
    void restore(const Checkpoint &checkpoint);

    // KV cache bytes per position of the full-attention layers (the part that grows with the context),
    // and the fixed bytes of the sliding layers' rings.
    size_t kvBytesPerPosition() const;
    size_t slidingKvBytes() const;

private:
    struct Layer {
        Lfm3LayerType type;
        std::vector<float> operatorNorm, postOperatorNorm, ffnNorm, postFfnNorm;
        Matrix w1, w2, w3;
        // conv
        Matrix inProj, outProj;
        std::vector<float> convWeight; // [kernel, hidden]: transposed from HF's [hidden, kernel]
        std::vector<float> convState;  // [kernel - 1, hidden], input of position p in row p % (kernel - 1)
        // attention
        Matrix qProj, kProj, vProj, oProj;
        std::vector<float> gateProj; // [heads, hidden], f32 in the model file
        std::vector<float> qNorm, kNorm;
        int slots = 0; // cache capacity in positions
        std::unique_ptr<uint16_t[]> keys, values; // f16 [slots, kvDim]
    };

    enum class Logits { None, Last, All };
    std::span<const float> forward(std::span<const int32_t> tokens, Logits logits);
    void conv(Layer &l, size_t n);
    void attention(Layer &l, size_t n);
    // The products of `input` ([n, cols]) with each matrix, into [n, rows] outputs.
    void products(std::initializer_list<Product> list, const float *input, size_t n);
    void rmsnorms(float *x, const std::vector<float> &weight, size_t n);
    int threadsFor(size_t n) const { return n == 1 ? options_.threads : options_.prefillThreads; }

    Lfm3Config config_;
    Options options_;
    ThreadPool pool_;
    int position_ = 0;
    Matrix embed_;
    std::vector<float> finalNorm_;
    std::vector<Layer> layers_;
    std::vector<float> fullInvFreq_, slidingInvFreq_;

    // scratch for a batch, sized once: [batch, dim] each
    QuantizedActivations quantized_;
    std::vector<float> x_, h_, out_, bcx_, y_, gate_, up_, q_, k_, v_, headGate_, attended_, scores_, logits_;
    std::vector<float> fullCos_, fullSin_, slidingCos_, slidingSin_; // [batch, headDim / 2]
};

} // namespace pi
