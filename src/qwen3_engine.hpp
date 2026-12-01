#pragma once

#include "engine.hpp"
#include "qwen3.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

// The fast Qwen3 forward pass (src/engine.hpp): the same model as Qwen3Reference (src/qwen3.hpp).
//
// Every layer is full attention: keys and values in f16, [position, kvHeads * headDim], a slot per
// position up to maxContext, reserved up front and touched as the sequence grows. Nothing is ever
// overwritten before the current position, so a checkpoint is just a position.
namespace pi {

class Qwen3Engine : public Engine {
public:
    Qwen3Engine(const ModelFile &model, Options options);
    explicit Qwen3Engine(const ModelFile &model) : Qwen3Engine(model, Options{}) {}

    const Qwen3Config &config() const { return config_; }
    int vocabSize() const override { return config_.vocabSize; }
    void reset() override { position_ = 0; }
    Checkpoint checkpoint() const override;
    void restore(const Checkpoint &checkpoint) override;
    size_t kvBytesPerPosition() const override;

private:
    struct Layer {
        std::vector<float> inputNorm, postAttentionNorm, qNorm, kNorm;
        Matrix qProj, kProj, vProj, oProj, gateProj, upProj, downProj;
        std::unique_ptr<uint16_t[]> keys, values; // f16 [maxContext, kvDim]
    };

    Qwen3Engine(const ModelFile &model, Options options, Qwen3Config config);
    std::span<const float> forward(std::span<const int32_t> tokens, Logits logits) override;
    void attention(Layer &l, size_t n);

    Qwen3Config config_;
    Matrix embed_;
    std::vector<float> finalNorm_;
    std::vector<Layer> layers_;
    std::vector<float> invFreq_;

    // scratch for a batch, sized once: [batch, dim] each
    std::vector<float> x_, h_, out_, gate_, up_, q_, k_, v_, attended_, scores_, logits_;
    std::vector<float> cos_, sin_; // [batch, headDim / 2]
};

} // namespace pi
