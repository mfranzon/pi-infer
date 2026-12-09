#pragma once

#include "engine.hpp"
#include "net.hpp"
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
// Four nodes (Qwen4Cluster, docs/PLAN.md 9.4): tensor parallelism over a Mesh. Every node holds the residual stream
// and the 4-stream mixers (replicated: their cost is lower than syncing them), and a slice of everything else:
// its experts (a placement: node_of[layer][expert]), the DeltaNet value and key heads, the attention query heads
// (and the KV head they use), a slice of the shared expert, of the PLE's table heads and of the vocabulary. Each
// block ends in one all-reduce of its 2048 outputs: two a layer. Rank 0 takes the tokens (the others `follow()`)
// and gathers the head's logits, as the top candidates of each node or whole.
//
// A batch of n tokens is n decodes: there is no batched prefill (the experts of a batch differ per token, and
// the low-bit formats have no matmul kernel yet).
namespace pi {

// Which node holds which routed expert: node_of[layer][expert] in 0..3 (plans/placement.json); for fewer nodes the
// owner is node_of * nodes / 4.
struct ExpertPlacement {
    std::vector<std::vector<uint8_t>> nodeOf;
    static ExpertPlacement load(const std::string &path);
};

struct Qwen4Cluster {
    Mesh *mesh = nullptr; // the cluster; rank 0 is the front node
    ExpertPlacement placement;
    // Candidates each node sends rank 0 from its logits: the engine returns -inf for the others (exact for greedy
    // decoding and for top-k / top-p sampling within topK candidates). 0: every logit goes to rank 0.
    int topK = 64;
};

class Qwen4Engine : public Engine {
public:
    // resident: read the weights (but the embedding) into memory of the engine's own, past the page cache
    // (src/resident_weights.hpp); false uses the mapped file as it is.
    Qwen4Engine(const ModelFile &model, Options options, bool resident = true);
    // One node of a cluster: loads only its slices of the weights (copied from the mapped file into memory of its
    // own). cluster.mesh->size() must be 1, 2 or 4.
    Qwen4Engine(const ModelFile &model, Options options, Qwen4Cluster cluster);
    explicit Qwen4Engine(const ModelFile &model) : Qwen4Engine(model, Options{}) {}
    ~Qwen4Engine() override;

    const Qwen4Config &config() const { return config_; }
    const ResidentWeights *resident() const { return resident_.get(); }
    size_t residentBytes() const;
    // The n-gram table's files (pim-convert --ngram), together every head once; required before the first token
    // if the model has a PLE layer and the table is not in the model file.
    // In a cluster node: only this node's heads must be present.
    void useNGramFiles(const std::vector<std::string> &paths);

    // Cluster: ranks above 0 call follow() and serve rank 0's decode and reset calls until it calls shutdown().
    // Rank 0 uses the Engine interface (decode / prefill / reset); checkpoints are single-node only.
    void follow();
    void shutdown();
    // Starts the per-part profile (and the mesh's sync statistics) on every node, from the next token.
    void startProfile();
    int rank() const { return rank_; }
    int nodes() const { return nodes_; }
    Mesh *mesh() const { return mesh_; }

    int vocabSize() const override { return config_.vocabSize; }
    void reset() override;
    Checkpoint checkpoint() const override;
    void restore(const Checkpoint &checkpoint) override;
    size_t kvBytesPerPosition() const override;

    // Where decode spends its time, accumulated over the tokens since resetProfile().
    enum Part { kPle, kPleRead, kMix, kMixProducts, kDelta, kDeltaProducts, kAttention, kRouter, kExperts, kHead, kOther, kSyncBlock, kSyncMoe, kSyncOther, kParts };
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

    // What this node holds of the model: everything when nodes == 1.
    struct Dims {
        size_t nkL = 0, nvL = 0, keyDimL = 0, valueDimL = 0, channelsL = 0;  // DeltaNet heads, widths
        size_t headsL = 0, headBegin = 0, kvBegin = 0, kvLocal = 0, kvDimL = 0, qDimL = 0; // attention
        size_t sharedL = 0, sharedBegin = 0;                                  // shared expert width
        size_t vocabL = 0, vocabBegin = 0;                                    // head rows
        size_t pleCols = 0, pleHeadBegin = 0, pleHeadEnd = 0;                 // PLE: input columns, table heads
    };
    Qwen4Engine(const ModelFile &model, Options options, Qwen4Config config, bool resident, Qwen4Cluster *cluster);
    void load(const ModelFile &model, bool resident);
    std::span<const float> step(int32_t token, bool computeLogits);
    void resetLocal();
    // x[0, n) summed over the nodes (a no-op on one node), timed as a sync.
    void sync(float *x, size_t n, int part);
    bool owns(int layer, int expert) const;
    std::span<const float> forward(std::span<const int32_t> tokens, Logits logits) override;
    std::span<const float> decodeOne(int32_t token, bool computeLogits);

    void mix(const Mixer &m, const float *h, float *x, float *inject);
    void deltaNet(DeltaNet &l, const float *x, float *out);
    void attention(Attention &l, const float *x, float *out);
    void moe(const Moe &l, int layer, const float *x, float *out);
    void ple(float *h);
    void lap(int part);
    void startPleRead(int32_t token);
    void finishPleRead();

    Qwen4Config config_;
    Mesh *mesh_ = nullptr;
    Qwen4Cluster cluster_;
    int rank_ = 0, nodes_ = 1;
    Dims dm_;
    std::vector<std::unique_ptr<uint8_t, void (*)(void *)>> arena_; // slices copied out of the model file
    std::vector<float> fullLogits_;
    bool stopped_ = false;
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
    std::vector<float> pleRows_, pleKV_, pleQuery_, pleGated_, pleNormed_; // pleKV_: key (hc * hidden) then value (hidden)

    struct PleRead;
    std::unique_ptr<PleRead> pleRead_;
    Profile profile_;
    std::chrono::steady_clock::time_point mark_;
};

} // namespace pi
