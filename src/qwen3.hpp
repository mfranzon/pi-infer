#pragma once

#include "json.hpp"
#include "kernels.hpp"
#include "model.hpp"

#include <cstdint>
#include <vector>

// Qwen3 (dense): a pre-norm transformer of GQA attention and SwiGLU layers. Written against HF's
// modeling_qwen3.py:
//
//   x = embed[token]
//   per layer:  x += o_proj(attention(input_layernorm(x)))
//               x += down_proj(silu(gate_proj h) * up_proj h),  h = post_attention_layernorm(x)
//   logits = embed · norm(x)                                  (tied head)
//
//   attention: q, k = rmsnorm per head (q_norm, k_norm), RoPE over the whole head (rotate-half);
//              softmax(q·k / sqrt(d)) v over every earlier position. No biases, no sliding window.
namespace pi {

struct Qwen3Config {
    int vocabSize = 0, hiddenSize = 0, intermediateSize = 0, numLayers = 0;
    int numHeads = 0, numKvHeads = 0, headDim = 0;
    float normEps = 0, ropeTheta = 0;

    // Throws on anything this implementation does not handle (biases, sliding windows, RoPE scaling, ...).
    static Qwen3Config fromJson(const json::Value &config);
};

// The f32 reference forward pass of Qwen3 (see ReferenceModel).
class Qwen3Reference : public ReferenceModel {
public:
    explicit Qwen3Reference(const ModelFile &model, int maxPositions = 4096);

    const Qwen3Config &config() const { return config_; }
    int numLayers() const override { return config_.numLayers; }
    int vocabSize() const override { return config_.vocabSize; }
    void reset() override;
    std::vector<float> forward(int32_t token, bool computeLogits = true) override;

private:
    struct Layer {
        std::vector<float> inputNorm, postAttentionNorm, qNorm, kNorm;
        Matrix qProj, kProj, vProj, oProj, gateProj, upProj, downProj;
        std::vector<float> keys, values; // [position, kvHeads * headDim]
    };

    void product(const Matrix &w, std::span<const float> x, std::span<float> y);
    void attention(Layer &layer, const std::vector<float> &h, std::vector<float> &out);

    Qwen3Config config_;
    int maxPositions_;
    Matrix embed_;
    std::vector<float> finalNorm_;
    std::vector<Layer> layers_;
    std::vector<float> invFreq_;
    QuantizedActivations quantized_;
};

} // namespace pi
