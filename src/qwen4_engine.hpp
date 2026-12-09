#pragma once

#include "engine.hpp"
#include "ngram_file.hpp"
#include "qwen4.hpp"
#include "resident_weights.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

// The fast Qwen4 forward pass (src/engine.hpp): the same model as Qwen4Reference (src/qwen4.hpp), a token at a
// time. The matrices are q4 or q8, the routed experts in whatever low-bit dtype the file gives each (q2k, q3k, ...:
// src/quant.hpp), all through the sdot kernels; the rest is f32 NEON code. The 8 chosen experts' gate_up
// products are one parallel step and their down projections another (src/qwen4_kernels.hpp), so a MoE layer is
// three steps: router + shared expert, gate_up, down.
//
// State: the DeltaNet layers keep their conv window and recurrent state in f32 (2 MB a layer, copied by a
// checkpoint); the attention layers an f16 KV cache, a slot per position up to the indexer budget (2048:
// sparse attention is not implemented, as in the reference). The PLE layer's 16 n-gram rows are read from the
// node files with pread on a helper thread started when the token arrives, so the read overlaps the layers
// before the PLE layer.
//
// A batch of n tokens is n decodes: there is no batched prefill (the experts of a batch differ per token, and
// the low-bit formats have no matmul kernel yet).
namespace pi {

class Qwen4Engine : public Engine {
public:
    // resident: read the weights (but the embedding) into memory of the engine's own, past the page cache
    // (src/resident_weights.hpp); false uses the mapped file as it is.
    Qwen4Engine(const ModelFile &model, Options options, bool resident = true);
    explicit Qwen4Engine(const ModelFile &model) : Qwen4Engine(model, Options{}) {}
    ~Qwen4Engine() override;

    const Qwen4Config &config() const { return config_; }
    const ResidentWeights *resident() const { return resident_.get(); }
    size_t residentBytes() const;
    // The n-gram table's files (pim-convert --ngram), together every head once; required before the first token
    // if the model has a PLE layer and the table is not in the model file.
    void useNGramFiles(const std::vector<std::string> &paths);

    int vocabSize() const override { return config_.vocabSize; }
    void reset() override;
    Checkpoint checkpoint() const override;
    void restore(const Checkpoint &checkpoint) override;
    size_t kvBytesPerPosition() const override;

    // Where decode spends its time, accumulated over the tokens since resetProfile().
    enum Part { kPle, kPleRead, kMix, kMixProducts, kDelta, kDeltaProducts, kAttention, kRouter, kExperts, kHead, kOther, kParts };
    static const char *partName(int part);
    struct Profile {
        std::array<double, kParts> seconds{};
        size_t tokens = 0;
    };
    const Profile &profile() const { return profile_; }
    void resetProfile() { profile_ = {}; }
    bool profiling = false;

private:
    struct Mixer {
        std::vector<float> norm; // 1 + w, [hc * hidden]
        Matrix down, up, inject;
    };
    struct DeltaNet {
        Matrix qkv, z, b, a, out;
        std::vector<float> conv, aLog, dtBias, norm;
        std::vector<float> convState, state; // [kernel - 1, channels]; [valueHeads, dk, dv]
    };
    struct Attention {
        Matrix q, k, v, o;
        std::vector<float> qNorm, kNorm;
        std::unique_ptr<uint16_t[]> keys, values; // f16 [maxContext, kvHeads * headDim]
    };
    struct Moe {
        Matrix router, sharedGate, sharedUp, sharedDown, sharedExpertGate;
        std::vector<Matrix> gateUp, down; // per expert
    };
    struct Layer {
        Mixer attnMix, mlpMix;
        bool full = false;
        DeltaNet delta;
        Attention attn;
        Moe moe;
    };
    struct Ple {
        NGramTable table; // the hash, and the rows if the model file holds them
        std::vector<NGramFile> files;
        std::vector<size_t> fileOfHead;
        Matrix key, value;
        std::vector<float> normKey, normQuery, normConv, conv;
        std::vector<float> convState; // [(kernel - 1) * dilation, hc * hidden], oldest first
        std::array<int64_t, 2> history{};
    };

    Qwen4Engine(const ModelFile &model, Options options, Qwen4Config config, bool resident);
    std::span<const float> forward(std::span<const int32_t> tokens, Logits logits) override;
    std::span<const float> decodeOne(int32_t token, bool computeLogits);

    void mix(const Mixer &m, const float *h, float *x, float *inject);
    void deltaNet(DeltaNet &l, const float *x, float *out);
    void attention(Attention &l, const float *x, float *out);
    void moe(const Moe &l, const float *x, float *out);
    void ple(float *h);
    void lap(int part);
    void startPleRead(int32_t token);
    void finishPleRead();

    Qwen4Config config_;
    std::unique_ptr<ResidentWeights> resident_;
    Matrix embed_, head_;
    Mixer finalMix_;
    std::vector<Layer> layers_;
    Ple ple_;
    std::vector<float> invFreq_;

    // scratch, sized once
    std::vector<float> allLogits_;
    std::vector<float> x_, out_, h_, hn_, low_, weights_, logits_;
    std::vector<float> raw_, qkv_, zv_, bv_, av_, o_;
    std::vector<float> qg_, kv_k_, kv_v_, attended_, scores_, cos_, sin_;
    std::vector<float> routerLogits_, sharedGate_, sharedUp_, gu_, expertOut_, moeSum_;
    std::vector<QuantizedActivations> acts_; // 8 chosen experts, then the shared expert
    std::vector<float> gates_, pleConv_;
    std::vector<float> pleRows_, pleKey_, pleValue_, pleQuery_, pleGated_, pleNormed_;

    struct PleRead;
    std::unique_ptr<PleRead> pleRead_;
    Profile profile_;
    std::chrono::steady_clock::time_point mark_;
};

} // namespace pi
