#pragma once

#include "expert_plan.hpp"
#include "json.hpp"
#include "kernels.hpp"
#include "model.hpp"
#include "ngram_file.hpp"

#include <array>
#include <cstdint>
#include <vector>

// Qwen4-35B-A3B, text only (model_type "qwen4_moe", the text model in config.json's text_config). Written
// against HF transformers 5.26.0's modeling_qwen4_moe.py. The residual is hc = 4 streams of `hidden` values
// (hyper-connections); there is no pre-norm or final norm of its own, the stream mixer's norm is the one:
//
//   H = [embed[token]] * hc
//   per layer:  H += ple(H, tokens)                               (one layer only, before its mixing)
//               x, inject = mix(H);  H += attention(x) ⊗ inject     (Gated DeltaNet or full attention)
//               x, inject = mix(H);  H += moe(x) ⊗ inject
//   logits = lm_head · mix(H)
//
//   mix:   Hn = rmsnorm per stream (1 + w);  m = sigmoid(up(silu(down(Hn) / hc)));
//          x = mean over streams of m * Hn;  inject = 2 sigmoid(inject_w · Hn / hc)
//   DeltaNet: q, k, v = silu(causalConv4(in_proj_qkv x)); q, k l2-normed per head, q / sqrt(dk);
//          per value head a [dk, dv] state S: S *= exp(g); S += k ⊗ beta (v - Sᵀk); o = Sᵀq,
//          g = -exp(A_log) softplus(a + dt_bias), beta = sigmoid(b); o = rmsnorm(o) w sigmoid(z); out_proj
//   attention: q (with an output gate), k rmsnorm per head (1 + w), RoPE on the first rotary dims
//          (rotate-half), softmax(q·k / sqrt(d)) v times sigmoid(gate), o_proj. The sparse-attention indexer
//          keeps every token up to `indexer_budget`, so up to that context this is exact; past it, refused.
//   moe:   softmax router, top-k renormalised; Σ w_e down_e(silu(gate_e x) up_e x)
//          + sigmoid(shared_gate · x) shared(x)
//   ple:   16 rows of a hashed bigram/trigram table (docs/qwen4-ngram-lookup.md) make e; per stream
//          g = <rmsnorm(key_proj e), rmsnorm(H)> / sqrt(hidden), signed sqrt; v = sigmoid(g) value_proj e;
//          H += v + silu(dilatedCausalConv(rmsnorm(v)))
namespace pi {

struct Qwen4Config {
    int vocabSize = 0, hiddenSize = 0, numLayers = 0;
    int numHeads = 0, numKvHeads = 0, headDim = 0, rotaryDim = 0;
    int linearKeyHeads = 0, linearValueHeads = 0, linearKeyDim = 0, linearValueDim = 0, linearConvKernel = 0;
    int numExperts = 0, expertsPerToken = 0, moeIntermediate = 0, sharedIntermediate = 0;
    bool normTopK = true;
    int hcCount = 0, hcLowRank = 0;
    int pleLayer = -1, pleEmbedDim = 0, ngramSize = 0, headsPerNgram = 0, pleConvKernel = 0;
    int eosToken = 0, indexerBudget = 0;
    float normEps = 0, ropeTheta = 0;
    std::vector<bool> fullAttention; // per layer: full attention, else Gated DeltaNet

    // Reads config.json (the text_config). Throws on anything this implementation does not handle.
    static Qwen4Config fromJson(const json::Value &config);
};

// The 16 rows of the PLE n-gram table for a token: hist = {token, previous, the one before} (-1 = none).
struct NGramHash {
    std::array<uint64_t, 3> multipliers{};
    std::vector<uint64_t> vocabSizes, offsets; // per head
    int eosToken = 0, headsPerNgram = 0;
    void rows(const int64_t hist[3], uint32_t *out) const;
    size_t heads() const { return vocabSizes.size(); }
    uint64_t headEnd(size_t h) const { return offsets[h] + vocabSizes[h]; } // head h: rows [offsets[h], headEnd(h))
};

// The PLE layer's n-gram table as the checkpoint stores it: one embedding, or shards of it joined along rows.
// `shards` is empty in a model file without the table (it lives in NGramFiles).
struct NGramTable {
    NGramHash hash;
    std::vector<Matrix> shards;
    size_t rowsPerShard = 0, cols = 0;
    void readRow(uint64_t row, float *out) const;
};

// The PLE layer's tensor names start with this (config.pleLayer >= 0).
std::string qwen4PlePrefix(const Qwen4Config &config);
NGramTable loadNGramTable(const ModelFile &model, const Qwen4Config &config);
// Head h of `heads` split over `nodes`: node n gets heads [n * heads / nodes, (n + 1) * heads / nodes).
NGramFileInfo ngramNodeRange(const NGramHash &hash, uint32_t cols, DType dtype, int node, int nodes);

// The f32 reference forward pass of Qwen4 (see ReferenceModel).
class Qwen4Reference : public ReferenceModel {
public:
    explicit Qwen4Reference(const ModelFile &model, int maxPositions = 2048);

    const Qwen4Config &config() const { return config_; }
    int numLayers() const override { return config_.numLayers; }
    int vocabSize() const override { return config_.vocabSize; }
    void reset() override;
    std::vector<float> forward(int32_t token, bool computeLogits = true) override;
    // Reads the n-gram table from these files (pim-convert --ngram) instead of the model file. Together they
    // must hold every head once.
    void useNGramFiles(const std::vector<std::string> &paths);
    // Computes the routed experts at these quantized dtypes (gate_up, down) whatever the model file holds:
    // each expert is quantized from the checkpoint's weights when first used and kept (the 40 x 256 experts
    // of Qwen4-35B-A3B end up at 9.6 GB as q2k). The rest of the model is untouched, so the difference to
    // the unquantized run is the experts' format alone.
    void quantizeExperts(DType gateUp, DType down);
    // ... with a dtype per expert (src/expert_plan.hpp); a non-quantized dtype keeps the checkpoint's weights.
    void quantizeExperts(ExpertPlan plan);
    // Called for every layer of every forward(): the experts the router chose (best first) and their weights.
    std::function<void(int layer, std::span<const int> experts, std::span<const float> weights)> onRoute;

private:
    struct Mixer {
        std::vector<float> norm; // 1 + w, [hc * hidden]
        Matrix down, up, inject;
    };
    struct DeltaNet {
        Matrix qkv, z, b, a, out;
        std::vector<float> conv, aLog, dtBias, norm; // conv [channels, kernel]
        std::vector<float> convState;                // [kernel - 1, channels], oldest first
        std::vector<double> state;                   // [valueHeads, dk, dv]
    };
    struct Attention {
        Matrix q, k, v, o;
        std::vector<float> qNorm, kNorm;
        std::vector<float> keys, values; // [position, kvHeads * headDim]
    };
    struct Moe {
        Matrix router, sharedGate, sharedUp, sharedDown, sharedExpertGate;
        std::vector<Matrix> gateUp, down; // per expert
        mutable std::vector<std::vector<uint8_t>> qGateUp, qDown; // quantizeExperts: made on first use
    };
    struct Layer {
        Mixer attnMix, mlpMix;
        bool full = false;
        DeltaNet delta;
        Attention attn;
        Moe moe;
    };
    struct Ple {
        NGramTable table;
        std::vector<NGramFile> files; // if not empty, the table is read from these
        std::vector<size_t> fileOfHead;
        Matrix key, value;
        std::vector<float> normKey, normQuery, normConv, conv; // conv [hc * hidden, kernel]
        std::vector<float> convState;                          // [(kernel - 1) * dilation, hc * hidden]
        std::array<int64_t, 2> history{};                      // the two previous tokens, -1 = none
    };

    void product(const Matrix &w, std::span<const float> x, std::span<float> y);
    void mix(const Mixer &m, const std::vector<float> &h, std::vector<float> &x, float inject[]) const;
    void deltaNet(DeltaNet &l, const std::vector<float> &x, std::vector<float> &out);
    void attention(Attention &l, const std::vector<float> &x, std::vector<float> &out);
    Matrix expert(const Moe &l, size_t e, bool down) const;
    void moe(const Moe &l, const std::vector<float> &x, std::vector<float> &out);
    void ple(int32_t token, std::vector<float> &h);

    Qwen4Config config_;
    int maxPositions_;
    Matrix embed_, head_;
    Mixer finalMix_;
    std::vector<Layer> layers_;
    Ple ple_;
    std::vector<float> invFreq_;
    QuantizedActivations quantized_;
    std::optional<ExpertPlan> expertPlan_;
    int routingLayer_ = 0;
};

} // namespace pi
