#pragma once

#include "dtype.hpp"
#include "json.hpp"
#include "kernels.hpp"
#include "model_file.hpp"

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

// LFM3 (LiquidAI): a hybrid of gated short convolutions and GQA attention layers, some with a sliding
// window, with sandwich norms. Written against HF's modeling_lfm3.py:
//
//   x = embed[token]
//   per layer:  x += post_operator_norm(operator(operator_norm(x)))
//               x += post_ffn_norm(w2(silu(w1 h) * w3 h)),  h = ffn_norm(x)
//   logits = embed · embedding_norm(x)                       (tied head; the final norm is "embedding_norm")
//
//   conv:      B, C, v = in_proj(h);  y = C * causalDepthwiseConv7(B * v);  out_proj(y)
//   attention: q, k = rmsnorm per head (q_norm, k_norm), RoPE (rotate-half); softmax(q·k / sqrt(d)) v,
//              each head times sigmoid(gate_proj(h)), then o_proj. Sliding layers see the last `window`
//              positions (the current one included). Full layers rotate only the first pairs (partial RoPE).
namespace pi {

enum class Lfm3LayerType : uint8_t { Conv, FullAttention, SlidingAttention };

struct Lfm3Config {
    struct Rope {
        float theta = 0;
        int rotatedPairs = 0; // pairs (j, j + headDim/2) rotated; the rest have frequency 0
    };

    int vocabSize = 0, hiddenSize = 0, intermediateSize = 0, numLayers = 0;
    int numHeads = 0, numKvHeads = 0, headDim = 0, convKernel = 0, slidingWindow = 0;
    float normEps = 0;
    std::vector<Lfm3LayerType> layerTypes;
    Rope fullRope, slidingRope;

    // Throws on anything this implementation does not handle (conv bias, other RoPE types, ...).
    static Lfm3Config fromJson(const json::Value &config);
};

// A tensor of the model file, checked against the expected shape. Vectors are widened to f32.
Matrix loadMatrix(const ModelFile &model, const std::string &name, size_t rows, size_t cols);
std::vector<float> loadVector(const ModelFile &model, const std::string &name, size_t n);

// The plain f32 forward pass, one token at a time: the reference the fast kernels are checked against.
// Weights are used from the mapped file in their stored dtype, widened to f32 (exact for bf16 and f16;
// q8 and q4 matrices are dequantized, so a quantized model measures the weight format alone); dot
// products accumulate in double. Matrix rows are split across ThreadPool::shared().
class Lfm3Reference {
public:
    explicit Lfm3Reference(const ModelFile &model, int maxPositions = 4096);

    const Lfm3Config &config() const { return config_; }
    int position() const { return position_; }
    void reset();

    // Feeds `token` at the next position. Returns the logits for the following token, or nothing when
    // computeLogits is false (prompt tokens whose logits nobody reads).
    std::vector<float> forward(int32_t token, bool computeLogits = true);

    // Quantized matrices through the decode kernels (int8 activations, src/kernels.hpp) instead of
    // dequantized f32 weights: what the fast engine computes, for measuring the kernels' effect.
    bool useKernels = false;

    // Called with each layer's output during forward(), for comparing hidden states.
    std::function<void(int layer, std::span<const float> hidden)> onLayerOutput;

private:
    struct Layer {
        Lfm3LayerType type;
        std::vector<float> operatorNorm, postOperatorNorm, ffnNorm, postFfnNorm;
        Matrix w1, w2, w3;
        // conv
        Matrix inProj, outProj;
        std::vector<float> convWeight;  // [hidden, kernel]
        std::vector<float> convState;   // [kernel - 1, hidden]: the last inputs, oldest first
        // attention
        Matrix qProj, kProj, vProj, oProj, gateProj;
        std::vector<float> qNorm, kNorm;
        std::vector<float> keys, values; // [position, kvHeads * headDim]
    };

    void product(const Matrix &w, std::span<const float> x, std::span<float> y);
    void conv(Layer &layer, const std::vector<float> &h, std::vector<float> &out);
    void attention(Layer &layer, const std::vector<float> &h, std::vector<float> &out);

    Lfm3Config config_;
    int maxPositions_;
    int position_ = 0;
    Matrix embed_;
    std::vector<float> finalNorm_;
    std::vector<Layer> layers_;
    std::vector<float> fullInvFreq_, slidingInvFreq_;
    QuantizedActivations quantized_;
};

} // namespace pi
