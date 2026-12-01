#pragma once

#include "engine.hpp"
#include "lfm3.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

// The fast LFM3 forward pass (src/engine.hpp): the same model as Lfm3Reference (src/lfm3.hpp).
//
// State per sequence:
//   attention layers: keys and values in f16, [slot, kvHeads * headDim], position p in slot p % slots.
//     Full layers have a slot per position up to maxContext. Sliding layers keep a ring of
//     window + batch - 1 slots: a batch writes all its keys before attending, and the first token of the
//     batch must still find its whole window. Memory is reserved up front but only touched as the
//     sequence grows.
//   conv layers: the last kernel - 1 inputs of the depthwise convolution, a ring indexed by position.
// A checkpoint copies the conv layers' inputs and the sliding layers' rings, ~4 MB for LFM3-1.7B.
namespace pi {

class Lfm3Engine : public Engine {
public:
    Lfm3Engine(const ModelFile &model, Options options);
    explicit Lfm3Engine(const ModelFile &model) : Lfm3Engine(model, Options{}) {}

    const Lfm3Config &config() const { return config_; }
    int vocabSize() const override { return config_.vocabSize; }
    void reset() override;
    Checkpoint checkpoint() const override;
    void restore(const Checkpoint &checkpoint) override;

    // The full-attention layers' KV bytes per position, and the fixed bytes of the sliding layers' rings.
    size_t kvBytesPerPosition() const override;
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

    Lfm3Engine(const ModelFile &model, Options options, Lfm3Config config);
    std::span<const float> forward(std::span<const int32_t> tokens, Logits logits) override;
    void conv(Layer &l, size_t n);
    void attention(Layer &l, size_t n);

    Lfm3Config config_;
    Matrix embed_;
    std::vector<float> finalNorm_;
    std::vector<Layer> layers_;
    std::vector<float> fullInvFreq_, slidingInvFreq_;

    // scratch for a batch, sized once: [batch, dim] each
    std::vector<float> x_, h_, out_, bcx_, y_, gate_, up_, q_, k_, v_, attended_, scores_, logits_;
    std::vector<float> fullCos_, fullSin_, slidingCos_, slidingSin_; // [batch, headDim / 2]
};

} // namespace pi
