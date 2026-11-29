#pragma once

#include "kernels.hpp"
#include "lfm3.hpp"
#include "thread_pool.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

// The fast LFM3 forward pass, one token at a time: the same model as Lfm3Reference (src/lfm3.hpp), with
// the matrices in q4 / q8 through the decode kernels and everything else in f32 NEON code over buffers
// allocated once.
//
// State per sequence:
//   attention layers: keys and values in f16, [slot, kvHeads * headDim]. Full layers have one slot per
//     position up to maxContext; sliding layers a ring of `window` slots (position p in slot p % window),
//     which is exactly the window they attend to. Memory is reserved up front but only touched as the
//     sequence grows.
//   conv layers: the last kernel - 1 inputs of the depthwise convolution, a ring indexed by position.
namespace pi {

class Lfm3Engine {
public:
    struct Options {
        int maxContext = 32768;
        int threads = 3; // decode is bandwidth-bound: 3 threads beat 4 on a Pi 5 (docs/PLAN.md, 5.3)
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

    void conv(Layer &l);
    void attention(Layer &l);
    void products(std::initializer_list<Product> list, std::span<const float> input);

    Lfm3Config config_;
    Options options_;
    ThreadPool pool_;
    int position_ = 0;
    Matrix embed_;
    std::vector<float> finalNorm_;
    std::vector<Layer> layers_;
    std::vector<float> fullInvFreq_, slidingInvFreq_;

    // scratch, sized once
    QuantizedActivations quantized_;
    std::vector<float> x_, h_, out_, bcx_, y_, gate_, up_, q_, k_, v_, headGate_, attended_, scores_, logits_;
    std::vector<float> fullCos_, fullSin_, slidingCos_, slidingSin_;
};

} // namespace pi
