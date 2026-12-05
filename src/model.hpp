#pragma once

#include "json.hpp"
#include "kernels.hpp"
#include "model_file.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

// What the tools need from a model without knowing which one it is. A .pim file says which by its
// config.json's model_type: "lfm3" (src/lfm3.hpp), "qwen3" (src/qwen3.hpp) or "qwen4_moe" (src/qwen4.hpp,
// reference only).
namespace pi {

// A tensor of the model file, checked against the expected shape. Vectors are widened to f32.
Matrix loadMatrix(const ModelFile &model, const std::string &name, size_t rows, size_t cols);
std::vector<float> loadVector(const ModelFile &model, const std::string &name, size_t n);

// Reading config.json: a positive int field, an optional bool, throwing "<model>: ..." on anything else.
int configInt(const json::Value &config, const char *key, const char *model);
bool configBool(const json::Value &config, const char *key, bool fallback);

// The plain f32 forward pass, one token at a time: the reference the fast kernels are checked against.
// Weights are used from the mapped file in their stored dtype, widened to f32 (exact for bf16 and f16;
// q8 and q4 matrices are dequantized, so a quantized model measures the weight format alone); dot
// products accumulate in double. Matrix rows are split across ThreadPool::shared().
class ReferenceModel {
public:
    virtual ~ReferenceModel() = default;

    virtual int numLayers() const = 0;
    virtual int vocabSize() const = 0; // logits per position: the embedding's rows
    int position() const { return position_; }
    virtual void reset() = 0;

    // Feeds `token` at the next position. Returns the logits for the following token, or nothing when
    // computeLogits is false (prompt tokens whose logits nobody reads).
    virtual std::vector<float> forward(int32_t token, bool computeLogits = true) = 0;

    // Quantized matrices through the decode kernels (int8 activations, src/kernels.hpp) instead of
    // dequantized f32 weights: what the fast engine computes, for measuring the kernels' effect.
    bool useKernels = false;

    // Called with each layer's output during forward(), for comparing hidden states.
    std::function<void(int layer, std::span<const float> hidden)> onLayerOutput;

protected:
    int position_ = 0;
};

// The reference for the model in `model` (by config.json's model_type).
std::unique_ptr<ReferenceModel> createReference(const ModelFile &model, int maxPositions = 4096);

} // namespace pi
