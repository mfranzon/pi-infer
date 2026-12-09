#include "qwen4_engine.hpp"
#include "engine_ops.hpp"
#include "qwen4_kernels.hpp"
#include "quant.hpp"
#include "resident_weights.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>

#include <sys/mman.h>
#include <unistd.h>

namespace pi {

namespace {

void require(bool ok, const std::string &what) {
    if (!ok) throw std::runtime_error("qwen4 engine: " + what);
}

const std::string kPrefix = "model.language_model.";

size_t kvBytes(const Qwen4Config &c) {
    size_t attention = 0;
    for (bool full : c.fullAttention) attention += full;
    return attention * 2 * size_t(c.numKvHeads) * size_t(c.headDim) * sizeof(uint16_t);
}

// A matrix the sdot kernels take (q4, q8, or a low-bit expert format).
Matrix quantized(const ResidentWeights *res, const ModelFile &model, const std::string &name, size_t rows, size_t cols) {
    Matrix m = loadMatrix(model, name, rows, cols);
    if (res) m.data = res->rebase(m.data);
    require(isQuantized(m.dtype), name + " is " + dtypeName(m.dtype) + ": convert the model with --dtype q4");
    return m;
}

// One of the few matrices the converter leaves in f32.
Matrix f32Matrix(const ResidentWeights *res, const ModelFile &model, const std::string &name, size_t rows, size_t cols) {
    Matrix m = loadMatrix(model, name, rows, cols);
    if (res) m.data = res->rebase(m.data);
    require(m.dtype == DType::F32, name + " is " + dtypeName(m.dtype) + ", expected f32");
    return m;
}

std::vector<float> offsetNorm(const ModelFile &model, const std::string &name, size_t n) {
    std::vector<float> w = loadVector(model, name, n);
    for (float &v : w) v = 1.0f + v; // HF's Qwen4 RMSNorm scales by (1 + w)
    return w;
}

void l2normalize(float *x, size_t n) {
    const float scale = static_cast<float>(1.0 / std::sqrt(double(ops::dot(x, x, n)) + 1e-6));
    for (size_t i = 0; i < n; i++) x[i] *= scale;
}

// ---- slices of the model file, for a node of a cluster

using Arena = std::vector<std::unique_ptr<uint8_t, void (*)(void *)>>;
struct Range {
    size_t begin, end;
};

uint8_t *allocate(Arena &arena, size_t bytes) {
    void *p = std::aligned_alloc(64, (std::max<size_t>(bytes, 1) + 63) / 64 * 64);
    if (!p) throw std::runtime_error("qwen4 engine: out of memory for a slice of " + std::to_string(bytes) + " bytes");
    arena.emplace_back(static_cast<uint8_t *>(p), std::free);
    return static_cast<uint8_t *>(p);
}

// The rows in `rows` (each a multiple of 4 rows; consecutive ranges end up one after the other) and the columns
// [c0, c1) of `full`, copied into memory of the arena's. Columns of a quantized matrix are blocks of 32 inside every
// row group, so only q4 and q8 (and f32) can be cut that way; every dtype can be cut by rows.
Matrix cut(Arena &arena, const Matrix &full, const std::vector<Range> &rows, size_t c0, size_t c1) {
    require(c0 <= c1 && c1 <= full.cols, "slice outside the matrix");
    const bool whole = c0 == 0 && c1 == full.cols;
    size_t newRows = 0;
    for (const Range &r : rows) {
        require(r.begin <= r.end && r.end <= full.rows, "slice outside the matrix");
        newRows += r.end - r.begin;
    }
    Matrix m{nullptr, full.dtype, newRows, c1 - c0};
    if (full.dtype == DType::F32) {
        uint8_t *out = allocate(arena, newRows * (c1 - c0) * 4);
        m.data = out;
        for (const Range &r : rows)
            for (size_t row = r.begin; row < r.end; row++, out += (c1 - c0) * 4)
                std::memcpy(out, full.data + (row * full.cols + c0) * 4, (c1 - c0) * 4);
        return m;
    }
    require(isQuantized(full.dtype), "cannot slice a " + std::string(dtypeName(full.dtype)) + " matrix");
    require(whole || full.dtype == DType::Q4 || full.dtype == DType::Q8, "columns of a " + std::string(dtypeName(full.dtype)) + " matrix cannot be cut");
    require(c0 % 32 == 0 && c1 % 32 == 0, "column slice not a multiple of 32");
    const size_t group = rowGroupBytes(full.dtype, full.cols), newGroup = rowGroupBytes(full.dtype, c1 - c0);
    uint8_t *out = allocate(arena, newRows / 4 * newGroup);
    m.data = out;
    const size_t qb = quantBlockBytes(full.dtype), blocks = full.cols / 32, nb = (c1 - c0) / 32, b0 = c0 / 32;
    for (const Range &r : rows) {
        require(r.begin % 4 == 0 && r.end % 4 == 0, "row slice not a multiple of 4");
        for (size_t g = r.begin / 4; g < r.end / 4; g++, out += newGroup) {
            const uint8_t *src = full.data + g * group;
            if (whole) {
                std::memcpy(out, src, group);
            } else {
                std::memcpy(out, src + b0 * qb, nb * qb);                                  // the blocks' quants
                std::memcpy(out + nb * qb, src + blocks * qb + b0 * 8, nb * 8);            // their scales: 4 f16 each
            }
        }
    }
    return m;
}

std::vector<float> cutVector(const std::vector<float> &v, size_t width, const std::vector<Range> &rows) {
    std::vector<float> out;
    for (const Range &r : rows) out.insert(out.end(), v.begin() + r.begin * width, v.begin() + r.end * width);
    return out;
}

float softplus(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); } // torch's threshold 20

} // namespace

using namespace ops;
using qwen4::sigmoid;
using qwen4::silu;

// The n-gram rows of the current token, read on a thread of their own.
struct Qwen4Engine::PleRead {
    std::vector<std::thread> threads;
    std::vector<std::string> errors;
};

const char *Qwen4Engine::partName(int part) {
    static const char *names[kParts] = {"ple (compute)", "ple n-gram read (wait)", "stream mixers (elementwise)", "stream mixers (products)", "deltanet (conv, state)", "deltanet (products)", "attention",
        "router + shared", "experts", "head", "embedding, residuals", "sync: attention / DeltaNet out", "sync: experts", "sync: PLE, logits"};
    return names[part];
}

void Qwen4Engine::lap(int part) {
    if (!profiling) return;
    const auto now = std::chrono::steady_clock::now();
    profile_.seconds[part] += std::chrono::duration<double>(now - mark_).count();
    mark_ = now;
}

ExpertPlacement ExpertPlacement::load(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("qwen4 engine: cannot read placement " + path);
    std::stringstream text;
    text << in.rdbuf();
    const json::Value v = json::parse(text.str());
    ExpertPlacement p;
    for (const json::Value &layer : v["node_of"].asArray()) {
        std::vector<uint8_t> row;
        for (const json::Value &e : layer.asArray()) row.push_back(uint8_t(e.asInt()));
        p.nodeOf.push_back(std::move(row));
    }
    return p;
}

Qwen4Engine::Qwen4Engine(const ModelFile &model, Options options, bool resident)
    : Qwen4Engine(model, options, Qwen4Config::fromJson(model.config()), resident, nullptr) {}

Qwen4Engine::Qwen4Engine(const ModelFile &model, Options options, Qwen4Cluster cluster)
    : Qwen4Engine(model, options, Qwen4Config::fromJson(model.config()), false, &cluster) {}

size_t Qwen4Engine::residentBytes() const {
    size_t bytes = resident_ ? resident_->bytes() : 0;
    return bytes;
}

Qwen4Engine::~Qwen4Engine() {
    if (pleRead_)
        for (std::thread &t : pleRead_->threads)
            if (t.joinable()) t.join();
    try {
        shutdown();
    } catch (...) {
    }
}

bool Qwen4Engine::owns(int layer, int expert) const {
    if (nodes_ == 1) return true;
    const auto &p = cluster_.placement.nodeOf;
    return int(p[size_t(layer)][size_t(expert)]) * nodes_ / 4 == rank_;
}

Qwen4Engine::Qwen4Engine(const ModelFile &model, Options options, Qwen4Config config, bool resident, Qwen4Cluster *cluster)
    : Engine(model, options, kvBytes(config)), config_(std::move(config)), arena_() {
    if (cluster && cluster->mesh && cluster->mesh->size() > 1) {
        cluster_ = *cluster;
        mesh_ = cluster_.mesh;
        nodes_ = mesh_->size();
        rank_ = mesh_->rank();
        require(nodes_ == 2 || nodes_ == 4, "a cluster has 1, 2 or 4 nodes");
        require(cluster_.placement.nodeOf.size() >= size_t(config_.numLayers), "the placement has fewer layers than the model");
        for (const auto &row : cluster_.placement.nodeOf) require(row.size() == size_t(config_.numExperts), "the placement has another expert count");
    }
    load(model, resident);
}

void Qwen4Engine::load(const ModelFile &model, bool resident) {
    const bool sliced = nodes_ > 1;
    const size_t N = size_t(nodes_), r = size_t(rank_);
    // The weights in memory of our own, but the embedding: a token reads one row of it. (A cluster node copies its
    // slices out of the mapped file instead.)
    if (resident && !sliced)
        resident_ = std::make_unique<ResidentWeights>(model, [](const TensorInfo &t) { return t.name.find("embed_tokens") == std::string::npos; });
    const ResidentWeights *res = resident_.get();
    const Qwen4Config &c = config_;
    options_.maxContext = std::min(options_.maxContext, c.indexerBudget);
    const size_t d = c.hiddenSize, hcd = size_t(c.hcCount) * d, hd = c.headDim, E = c.numExperts, ff = c.moeIntermediate;
    const size_t keyDim = size_t(c.linearKeyHeads) * c.linearKeyDim, valueDim = size_t(c.linearValueHeads) * c.linearValueDim;
    const size_t channels = 2 * keyDim + valueDim, kvDim = size_t(c.numKvHeads) * hd, qDim = size_t(c.numHeads) * hd;
    require(d % 32 == 0 && ff % 32 == 0 && hcd % 32 == 0 && c.hcLowRank % 32 == 0 && hd % 8 == 0 && c.rotaryDim % 8 == 0 &&
            c.linearValueDim % 4 == 0 && c.linearKeyDim % 4 == 0 && c.sharedIntermediate % 32 == 0,
        "unsupported dimensions");
    require(c.hcCount <= 16, "hc_count above 16");
    require(size_t(c.linearKeyHeads) % N == 0 && size_t(c.linearValueHeads) % N == 0 && size_t(c.numHeads) % N == 0 &&
            size_t(c.sharedIntermediate) % (32 * N) == 0 && size_t(c.vocabSize) % (4 * N) == 0 && size_t(c.pleEmbedDim) % (32 * N) == 0,
        "the model's heads and widths do not split over " + std::to_string(N) + " nodes");

    Dims &m = dm_;
    m.nkL = size_t(c.linearKeyHeads) / N, m.nvL = size_t(c.linearValueHeads) / N;
    m.keyDimL = m.nkL * c.linearKeyDim, m.valueDimL = m.nvL * c.linearValueDim, m.channelsL = 2 * m.keyDimL + m.valueDimL;
    m.headsL = size_t(c.numHeads) / N, m.headBegin = r * m.headsL;
    const size_t group = size_t(c.numHeads) / size_t(c.numKvHeads);
    m.kvBegin = m.headBegin / group, m.kvLocal = (m.headBegin + m.headsL - 1) / group + 1 - m.kvBegin;
    m.kvDimL = m.kvLocal * hd, m.qDimL = m.headsL * hd;
    m.sharedL = size_t(c.sharedIntermediate) / N, m.sharedBegin = r * m.sharedL;
    m.vocabL = size_t(c.vocabSize) / N, m.vocabBegin = r * m.vocabL;
    m.pleCols = size_t(c.pleEmbedDim) / N;
    if (c.pleLayer >= 0) {
        const size_t heads = loadNGramTable(model, c).hash.heads();
        require(heads % N == 0, "the n-gram table's heads do not split over the nodes");
        m.pleHeadBegin = r * heads / N, m.pleHeadEnd = (r + 1) * heads / N;
    }

    // A quantized matrix: whole, or (a cluster node) the given rows and columns copied out of the model file.
    const auto matrix = [&](const std::string &name, size_t rows, size_t cols, std::vector<Range> rr = {}, size_t c0 = 0, size_t c1 = SIZE_MAX) {
        if (!sliced) return quantized(res, model, name, rows, cols);
        Matrix full = loadMatrix(model, name, rows, cols);
        require(isQuantized(full.dtype), name + " is " + dtypeName(full.dtype) + ": convert the model with --dtype q4");
        if (rr.empty()) rr = {{0, rows}};
        return cut(arena_, full, rr, c0, c1 == SIZE_MAX ? cols : c1);
    };
    const auto f32matrix = [&](const std::string &name, size_t rows, size_t cols) {
        if (!sliced) return f32Matrix(res, model, name, rows, cols);
        Matrix full = loadMatrix(model, name, rows, cols);
        require(full.dtype == DType::F32, name + " is " + dtypeName(full.dtype) + ", expected f32");
        return cut(arena_, full, {{0, rows}}, 0, cols);
    };

    embed_ = quantized(res, model, kPrefix + "embed_tokens.weight", c.vocabSize, d);
    head_ = matrix("lm_head.weight", c.vocabSize, d, {{m.vocabBegin, m.vocabBegin + m.vocabL}});
    invFreq_ = invFrequencies(c.ropeTheta, c.rotaryDim / 2, c.rotaryDim);

    const auto loadMixer = [&](const std::string &p, bool inject) {
        Mixer mx;
        mx.norm = offsetNorm(model, p + "hc_norm.weight", hcd);
        mx.down = matrix(p + "input_mix_weight_down.weight", c.hcLowRank, hcd);
        mx.up = matrix(p + "input_mix_weight_up.weight", hcd, c.hcLowRank);
        if (inject) mx.inject = f32matrix(p + "block_inject_weight.weight", c.hcCount, hcd);
        return mx;
    };
    finalMix_ = loadMixer(kPrefix + "hyper_connection_mixer.", false);

    const size_t slots = size_t(options_.maxContext);
    for (int i = 0; i < c.numLayers; i++) {
        const std::string p = kPrefix + "layers." + std::to_string(i) + ".";
        Layer l;
        l.full = c.fullAttention[i];
        l.attnMix = loadMixer(p + "attn_hyper_connection.", true);
        l.mlpMix = loadMixer(p + "mlp_hyper_connection.", true);
        if (l.full) {
            const std::string a = p + "self_attn.";
            l.attn.q = matrix(a + "q_proj.weight", size_t(c.numHeads) * hd * 2, d, {{m.headBegin * 2 * hd, (m.headBegin + m.headsL) * 2 * hd}});
            l.attn.k = matrix(a + "k_proj.weight", kvDim, d, {{m.kvBegin * hd, (m.kvBegin + m.kvLocal) * hd}});
            l.attn.v = matrix(a + "v_proj.weight", kvDim, d, {{m.kvBegin * hd, (m.kvBegin + m.kvLocal) * hd}});
            l.attn.o = matrix(a + "o_proj.weight", d, qDim, {}, m.headBegin * hd, (m.headBegin + m.headsL) * hd);
            l.attn.qNorm = offsetNorm(model, a + "q_norm.weight", hd);
            l.attn.kNorm = offsetNorm(model, a + "k_norm.weight", hd);
            l.attn.keys.reset(new uint16_t[slots * m.kvDimL]); // pages are only touched as positions are written
            l.attn.values.reset(new uint16_t[slots * m.kvDimL]);
        } else {
            const std::string a = p + "linear_attn.";
            // this node's channels: its key heads' q and k, then its value heads' v
            const size_t k0 = r * m.keyDimL, v0 = r * m.valueDimL;
            const std::vector<Range> qkv = {{k0, k0 + m.keyDimL}, {keyDim + k0, keyDim + k0 + m.keyDimL}, {2 * keyDim + v0, 2 * keyDim + v0 + m.valueDimL}};
            l.delta.qkv = matrix(a + "in_proj_qkv.weight", channels, d, qkv);
            l.delta.z = matrix(a + "in_proj_z.weight", valueDim, d, {{v0, v0 + m.valueDimL}});
            l.delta.b = matrix(a + "in_proj_b.weight", c.linearValueHeads, d, {{r * m.nvL, (r + 1) * m.nvL}});
            l.delta.a = matrix(a + "in_proj_a.weight", c.linearValueHeads, d, {{r * m.nvL, (r + 1) * m.nvL}});
            l.delta.out = matrix(a + "out_proj.weight", d, valueDim, {}, v0, v0 + m.valueDimL);
            l.delta.conv = cutVector(loadVector(model, a + "conv1d.weight", channels * c.linearConvKernel), size_t(c.linearConvKernel), qkv);
            l.delta.aLog = cutVector(loadVector(model, a + "A_log", c.linearValueHeads), 1, {{r * m.nvL, (r + 1) * m.nvL}});
            l.delta.dtBias = cutVector(loadVector(model, a + "dt_bias", c.linearValueHeads), 1, {{r * m.nvL, (r + 1) * m.nvL}});
            l.delta.norm = loadVector(model, a + "norm.weight", c.linearValueDim); // plain w, not 1 + w
        }
        const std::string mp = p + "mlp.";
        const std::vector<Range> shared = {{m.sharedBegin, m.sharedBegin + m.sharedL}};
        l.moe.router = matrix(mp + "gate.weight", E, d);
        l.moe.sharedGate = matrix(mp + "shared_expert.gate_proj.weight", c.sharedIntermediate, d, shared);
        l.moe.sharedUp = matrix(mp + "shared_expert.up_proj.weight", c.sharedIntermediate, d, shared);
        l.moe.sharedDown = matrix(mp + "shared_expert.down_proj.weight", d, c.sharedIntermediate, {}, m.sharedBegin, m.sharedBegin + m.sharedL);
        l.moe.sharedExpertGate = f32matrix(mp + "shared_expert_gate.weight", 1, d);
        const TensorInfo *fused = model.find(mp + "experts.gate_up_proj");
        const auto copyOf = [&](const Matrix &whole) { return cut(arena_, whole, {{0, whole.rows}}, 0, whole.cols); };
        for (size_t e = 0; e < size_t(E); e++) {
            const bool mine = owns(i, int(e));
            if (!mine) { // another node's expert
                l.moe.gateUp.push_back({});
                l.moe.down.push_back({});
                continue;
            }
            if (fused) { // one tensor of all experts, in one dtype
                const TensorInfo &g = *fused, &dn = model.tensor(mp + "experts.down_proj");
                require(g.shape == std::vector<uint64_t>{size_t(E), 2 * ff, d} && dn.shape == std::vector<uint64_t>{size_t(E), d, ff} &&
                        isQuantized(g.dtype) && isQuantized(dn.dtype),
                    "unexpected expert tensors in layer " + std::to_string(i));
                const uint8_t *gData = res ? res->rebase(model.data(g)) : model.data(g), *dData = res ? res->rebase(model.data(dn)) : model.data(dn);
                Matrix gu{gData + e * tensorBytes(g.dtype, {2 * ff, d}), g.dtype, 2 * ff, d};
                Matrix dw{dData + e * tensorBytes(dn.dtype, {d, ff}), dn.dtype, d, ff};
                l.moe.gateUp.push_back(sliced ? copyOf(gu) : gu);
                l.moe.down.push_back(sliced ? copyOf(dw) : dw);
            } else { // pim-convert --experts-plan: a tensor per expert, each in its own dtype
                const std::string n = mp + "experts." + std::to_string(e) + ".";
                l.moe.gateUp.push_back(matrix(n + "gate_up_proj", 2 * ff, d));
                l.moe.down.push_back(matrix(n + "down_proj", d, ff));
            }
        }
        layers_.push_back(std::move(l));
    }

    if (c.pleLayer >= 0) {
        const std::string p = qwen4PlePrefix(c);
        ple_.table = loadNGramTable(model, c);
        ple_.key = matrix(p + "key_proj.weight", hcd, c.pleEmbedDim, {}, r * m.pleCols, (r + 1) * m.pleCols);
        ple_.value = matrix(p + "value_proj.weight", d, c.pleEmbedDim, {}, r * m.pleCols, (r + 1) * m.pleCols);
        ple_.normKey = offsetNorm(model, p + "norm_key.weight", hcd);
        ple_.normQuery = offsetNorm(model, p + "norm_query.weight", hcd);
        ple_.normConv = offsetNorm(model, p + "norm_conv.weight", hcd);
        ple_.conv = loadVector(model, p + "conv1d.weight", hcd * c.pleConvKernel);
        pleRows_.resize(m.pleCols);
        pleKV_.resize(hcd + d), pleConv_.resize(hcd), pleQuery_.resize(hcd), pleGated_.resize(hcd), pleNormed_.resize(hcd);
    }

    x_.resize(d), out_.resize(d), h_.resize(hcd), hn_.resize(hcd), low_.resize(size_t(c.hcLowRank)), weights_.resize(hcd);
    logits_.resize(m.vocabL);
    if (sliced && mesh_->rank() == 0) fullLogits_.resize(size_t(c.vocabSize));
    raw_.resize(m.channelsL), qkv_.resize(m.channelsL), zv_.resize(m.valueDimL), bv_.resize(m.nvL), av_.resize(m.nvL), o_.resize(m.valueDimL);
    gates_.resize(m.qDimL), qg_.resize(m.qDimL * 2), kv_k_.resize(m.kvDimL), kv_v_.resize(m.kvDimL), attended_.resize(m.qDimL);
    scores_.resize(m.headsL * slots);
    cos_.resize(size_t(c.rotaryDim) / 2), sin_.resize(size_t(c.rotaryDim) / 2);
    const size_t k = size_t(c.expertsPerToken);
    routerLogits_.resize(E), sharedGate_.resize(m.sharedL), sharedUp_.resize(m.sharedL);
    gu_.resize(k * 2 * ff), expertOut_.resize((k + 1) * d), moeSum_.resize(d);
    acts_.resize(k + 1);
    resetLocal();

    if (sliced) {
        // The slices are copies: let the page cache forget the file (the kernel would evict it, but we need the RAM).
#ifdef __linux__
        for (const TensorInfo &t : model.tensors()) {
            if (t.name.find("embed_tokens") != std::string::npos || t.nbytes == 0) continue;
            const uintptr_t begin = (reinterpret_cast<uintptr_t>(t.data) + 4095) / 4096 * 4096, end = (reinterpret_cast<uintptr_t>(t.data) + t.nbytes) / 4096 * 4096;
            if (end > begin) ::madvise(reinterpret_cast<void *>(begin), end - begin, MADV_DONTNEED);
        }
#endif
    }
}

void Qwen4Engine::useNGramFiles(const std::vector<std::string> &paths) {
    const NGramHash &h = ple_.table.hash;
    require(config_.pleLayer >= 0, "the model has no n-gram table");
    std::vector<NGramFile> files;
    std::vector<size_t> fileOfHead(h.heads(), SIZE_MAX);
    for (const std::string &path : paths) {
        NGramFile f(path);
        const NGramFileInfo &i = f.info();
        require(i.cols == ple_.table.cols && i.headCount > 0 && i.firstHead + i.headCount <= h.heads(),
            path + ": does not fit this model's n-gram table");
        require(i.firstRow == h.offsets[i.firstHead] && i.firstRow + i.rowCount == h.headEnd(i.firstHead + i.headCount - 1),
            path + ": its rows are not those of its heads in this model");
        for (size_t k = i.firstHead; k < i.firstHead + i.headCount; k++) {
            require(fileOfHead[k] == SIZE_MAX, path + ": n-gram head " + std::to_string(k) + " is in two files");
            fileOfHead[k] = files.size();
        }
        files.push_back(std::move(f));
    }
    for (size_t k = dm_.pleHeadBegin; k < dm_.pleHeadEnd; k++) require(fileOfHead[k] != SIZE_MAX, "no n-gram file holds head " + std::to_string(k));
    ple_.files = std::move(files);
    ple_.fileOfHead = std::move(fileOfHead);
}

namespace {
enum Op : int32_t { kDecode = 0, kReset = 1, kStop = 2, kProfile = 3 };
struct Command {
    int32_t op, token, computeLogits, pad;
};
} // namespace

void Qwen4Engine::reset() {
    if (mesh_ && rank_ == 0 && !stopped_) {
        Command cmd{kReset, 0, 0, 0};
        mesh_->broadcast(&cmd, sizeof cmd);
    }
    resetLocal();
}

void Qwen4Engine::startProfile() {
    if (mesh_ && rank_ == 0 && !stopped_) {
        Command cmd{kProfile, 0, 0, 0};
        mesh_->broadcast(&cmd, sizeof cmd);
    }
    profiling = true;
    resetProfile();
    if (mesh_) {
        mesh_->resetStats();
        mesh_->sample(true);
    }
}

void Qwen4Engine::shutdown() {
    if (mesh_ && rank_ == 0 && !stopped_) {
        stopped_ = true;
        Command cmd{kStop, 0, 0, 0};
        mesh_->broadcast(&cmd, sizeof cmd);
    }
}

void Qwen4Engine::follow() {
    require(mesh_ && rank_ > 0, "follow() is for the nodes above rank 0");
    for (;;) {
        Command cmd;
        mesh_->broadcast(&cmd, sizeof cmd);
        if (cmd.op == kStop) return;
        if (cmd.op == kReset) resetLocal();
        else if (cmd.op == kProfile) {
            profiling = true;
            resetProfile();
            mesh_->resetStats();
            mesh_->sample(true);
        }
        else if (cmd.op == kDecode) step(cmd.token, cmd.computeLogits != 0);
        else throw std::runtime_error("qwen4 engine: unknown command from rank 0");
    }
}

void Qwen4Engine::sync(float *x, size_t n, int part) {
    if (!mesh_) return;
    lap(kOther);
    mesh_->allReduce(x, n);
    lap(part);
}

void Qwen4Engine::resetLocal() {
    const Qwen4Config &c = config_;
    position_ = 0;
    for (Layer &l : layers_)
        if (!l.full) {
            l.delta.convState.assign(size_t(c.linearConvKernel - 1) * dm_.channelsL, 0.0f);
            l.delta.state.assign(dm_.nvL * c.linearKeyDim * c.linearValueDim, 0.0f);
        }
    ple_.convState.assign(size_t(std::max(c.pleConvKernel - 1, 0)) * size_t(std::max(c.ngramSize, 1)) * size_t(c.hcCount) * size_t(c.hiddenSize), 0.0f);
    ple_.history = {-1, -1};
}

// The f32 state of the DeltaNet layers and the PLE conv in `conv`, layer by layer (conv window, then recurrent
// state), then the PLE window and its two history tokens; the f16 caches are not copied: no slot before the
// checkpoint's position is ever overwritten.
Engine::Checkpoint Qwen4Engine::checkpoint() const {
    require(nodes_ == 1, "checkpoints are single-node only");
    Checkpoint cp;
    cp.position = position_;
    for (const Layer &l : layers_)
        if (!l.full) cp.conv.push_back(l.delta.convState), cp.conv.push_back(l.delta.state);
    cp.conv.push_back(ple_.convState);
    cp.conv.push_back({float(ple_.history[0]), float(ple_.history[1])});
    return cp;
}

void Qwen4Engine::restore(const Checkpoint &cp) {
    require(nodes_ == 1, "checkpoints are single-node only");
    require(cp.position >= 0 && cp.position <= position_, "checkpoint is ahead of the sequence");
    size_t at = 0;
    for (Layer &l : layers_)
        if (!l.full) l.delta.convState = cp.conv[at++], l.delta.state = cp.conv[at++];
    ple_.convState = cp.conv[at++];
    ple_.history = {int64_t(cp.conv[at][0]), int64_t(cp.conv[at][1])};
    position_ = cp.position;
}

size_t Qwen4Engine::kvBytesPerPosition() const { return kvBytes(config_); }

void Qwen4Engine::mix(const Mixer &m, const float *h, float *x, float *inject) {
    const Qwen4Config &c = config_;
    const size_t d = c.hiddenSize, hc = size_t(c.hcCount);
    std::copy(h, h + hc * d, hn_.begin());
    for (size_t s = 0; s < hc; s++) rmsnorm(hn_.data() + s * d, m.norm.data() + s * d, d, c.normEps);
    lap(kMix);
    products({{&m.down, low_.data()}}, hn_.data(), 1);
    lap(kMixProducts);
    for (float &v : low_) v /= float(hc);
    qwen4::siluInPlace(low_.data(), low_.size());
    products({{&m.up, weights_.data()}}, low_.data(), 1);
    lap(kMixProducts);
    const float inv = 1.0f / float(hc);
    qwen4::sigmoidInPlace(weights_.data(), hc * d);
    for (size_t j = 0; j < d; j++) {
        float sum = 0;
        for (size_t s = 0; s < hc; s++) sum += weights_[s * d + j] * hn_[s * d + j];
        x[j] = sum * inv;
    }
    if (inject) {
        float in[16];
        qwen4::matvecF32(m.inject, hn_.data(), in);
        for (size_t s = 0; s < hc; s++) inject[s] = 2.0f * sigmoid(in[s] / float(hc));
    }
    lap(kMix);
}

void Qwen4Engine::deltaNet(DeltaNet &l, const float *x, float *out) {
    const Qwen4Config &c = config_;
    const size_t nk = dm_.nkL, nv = dm_.nvL, dk = c.linearKeyDim, dv = c.linearValueDim;
    const size_t keyDim = dm_.keyDimL, valueDim = dm_.valueDimL, channels = dm_.channelsL, K = c.linearConvKernel;

    lap(kOther);
    products({{&l.qkv, raw_.data()}, {&l.z, zv_.data()}, {&l.b, bv_.data()}, {&l.a, av_.data()}}, x, 1);
    lap(kDeltaProducts);
    // causal depthwise conv over the last K inputs (state oldest first), then silu
    for (size_t ch = 0; ch < channels; ch++) {
        float sum = l.conv[ch * K + K - 1] * raw_[ch];
        for (size_t k = 0; k + 1 < K; k++) sum += l.conv[ch * K + k] * l.convState[k * channels + ch];
        qkv_[ch] = sum;
    }
    qwen4::siluInPlace(qkv_.data(), channels);
    std::copy(l.convState.begin() + channels, l.convState.end(), l.convState.begin());
    std::copy(raw_.begin(), raw_.end(), l.convState.end() - channels);

    float *q = qkv_.data(), *k = qkv_.data() + keyDim, *v = qkv_.data() + 2 * keyDim;
    const float qScale = 1.0f / std::sqrt(float(dk));
    for (size_t h = 0; h < nk; h++) {
        l2normalize(q + h * dk, dk);
        l2normalize(k + h * dk, dk);
        for (size_t i = 0; i < dk; i++) q[h * dk + i] *= qScale;
    }
    const size_t group = nv / nk;
    qwen4::sigmoidInPlace(zv_.data(), valueDim);
    pool_.parallelFor(
        nv, 1,
        [&](size_t begin, size_t end) {
            for (size_t h = begin; h < end; h++) {
                const float beta = sigmoid(bv_[h]);
                const float g = -std::exp(l.aLog[h]) * softplus(av_[h] + l.dtBias[h]);
                float *oh = o_.data() + h * dv;
                qwen4::deltaHead(l.state.data() + h * dk * dv, q + (h / group) * dk, k + (h / group) * dk, v + h * dv,
                    std::exp(g), beta, dk, dv, oh);
                // gated RMSNorm: rmsnorm(o) * w * sigmoid(z)
                rmsnorm(oh, l.norm.data(), dv, c.normEps);
                for (size_t j = 0; j < dv; j++) oh[j] *= zv_[h * dv + j];
            }
        },
        options_.threads);
    lap(kDelta);
    products({{&l.out, out}}, o_.data(), 1);
    lap(kDeltaProducts);
    sync(out, size_t(c.hiddenSize), kSyncBlock);
}

void Qwen4Engine::attention(Attention &l, const float *x, float *out) {
    const Qwen4Config &c = config_;
    const size_t hd = c.headDim, heads = dm_.headsL, kvHeads = dm_.kvLocal, kvDim = dm_.kvDimL, group = size_t(c.numHeads / c.numKvHeads);
    const size_t slots = size_t(options_.maxContext), pos = size_t(position_);

    products({{&l.q, qg_.data()}, {&l.k, kv_k_.data()}, {&l.v, kv_v_.data()}}, x, 1);
    // q_proj gives each head its query then its output gate: [head, 2 * headDim]
    for (size_t h = 0; h < heads; h++) {
        float *qh = qg_.data() + h * 2 * hd;
        rmsnorm(qh, l.qNorm.data(), hd, c.normEps);
        rope(qh, cos_.data(), sin_.data(), size_t(c.rotaryDim));
    }
    for (size_t h = 0; h < kvHeads; h++) {
        rmsnorm(kv_k_.data() + h * hd, l.kNorm.data(), hd, c.normEps);
        rope(kv_k_.data() + h * hd, cos_.data(), sin_.data(), size_t(c.rotaryDim));
    }
    toF16(kv_k_.data(), l.keys.get() + pos * kvDim, kvDim);
    toF16(kv_v_.data(), l.values.get() + pos * kvDim, kvDim);

    const float scale = 1.0f / std::sqrt(float(hd));
    for (size_t h = 0; h < heads; h++) std::copy(qg_.begin() + h * 2 * hd + hd, qg_.begin() + (h + 1) * 2 * hd, gates_.begin() + h * hd);
    qwen4::sigmoidInPlace(gates_.data(), heads * hd);
    pool_.parallelFor(
        heads, 1,
        [&](size_t begin, size_t end) {
            for (size_t h = begin; h < end; h++) {
                const size_t offset = ((dm_.headBegin + h) / group - dm_.kvBegin) * hd;
                const float *qh = qg_.data() + h * 2 * hd;
                float *o = attended_.data() + h * hd;
                const float total = attendF16(qh, l.keys.get() + offset, l.values.get() + offset, 0, pos + 1, slots, kvDim, hd,
                    scale, scores_.data() + h * slots, o);
                const float inv = 1.0f / total;
                for (size_t j = 0; j < hd; j++) o[j] *= inv * gates_[h * hd + j];
            }
        },
        options_.threads);
    products({{&l.o, out}}, attended_.data(), 1);
    lap(kAttention);
    sync(out, size_t(c.hiddenSize), kSyncBlock);
}

void Qwen4Engine::moe(const Moe &l, int layer, const float *x, float *out) {
    const Qwen4Config &c = config_;
    const size_t d = c.hiddenSize, ff = c.moeIntermediate, sf = dm_.sharedL, E = c.numExperts, k = c.expertsPerToken;

    // step 1: router and the shared expert's gate and up, one input
    quantizeActivations(std::span(x, d), quantized_);
    {
        const Product list[] = {{&l.router, routerLogits_.data()}, {&l.sharedGate, sharedGate_.data()}, {&l.sharedUp, sharedUp_.data()}};
        matvec(pool_, list, quantized_, options_.threads);
    }
    const float top = *std::max_element(routerLogits_.begin(), routerLogits_.end());
    double total = 0;
    std::vector<double> probs(E);
    for (size_t e = 0; e < E; e++) total += (probs[e] = std::exp(double(routerLogits_[e]) - top));
    for (double &p : probs) p /= total;
    std::vector<int> order(E);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + k, order.end(),
        [&](int a, int b) { return probs[a] > probs[b] || (probs[a] == probs[b] && a < b); });
    double chosen = 0;
    for (size_t i = 0; i < k; i++) chosen += probs[order[i]];
    qwen4::siluMul(sharedGate_.data(), sharedUp_.data(), sharedGate_.data(), sf);
    quantizeActivations(std::span(sharedGate_.data(), sf), acts_[k]);
    lap(kRouter);

    // the chosen experts this node holds (all of them on one node), j-th local = i-th chosen
    size_t mine[16], local = 0;
    for (size_t i = 0; i < k; i++)
        if (owns(layer, order[i])) mine[local++] = i;

    // step 2: their gate_up products
    if (local) {
        Product list[16];
        for (size_t j = 0; j < local; j++) list[j] = {&l.gateUp[order[mine[j]]], gu_.data() + j * 2 * ff};
        matvec(pool_, std::span<const Product>(list, local), quantized_, options_.threads);
    }
    std::vector<float> act(ff);
    for (size_t j = 0; j < local; j++) {
        const float *g = gu_.data() + j * 2 * ff;
        qwen4::siluMul(g, g + ff, act.data(), ff);
        quantizeActivations(act, acts_[j]);
    }
    // step 3: their down projections, each on its own activations, and the shared expert's (this node's part)
    {
        qwen4::EachProduct list[16];
        for (size_t j = 0; j < local; j++) list[j] = {&l.down[order[mine[j]]], &acts_[j], expertOut_.data() + j * d};
        list[local] = {&l.sharedDown, &acts_[k], expertOut_.data() + k * d};
        qwen4::matvecEach(pool_, std::span<const qwen4::EachProduct>(list, local + 1), options_.threads);
    }
    float gateDot;
    qwen4::matvecF32(l.sharedExpertGate, x, &gateDot);
    const float sharedWeight = sigmoid(gateDot);
    std::fill(moeSum_.begin(), moeSum_.end(), 0.0f);
    for (size_t j = 0; j < local; j++) {
        const int e = order[mine[j]];
        const float w = float(c.normTopK ? probs[e] / chosen : probs[e]);
        const float *y = expertOut_.data() + j * d;
        for (size_t t = 0; t < d; t++) moeSum_[t] += w * y[t];
    }
    const float *y = expertOut_.data() + k * d;
    for (size_t j = 0; j < d; j++) out[j] = moeSum_[j] + sharedWeight * y[j];
    lap(kExperts);
    sync(out, d, kSyncMoe);
}

void Qwen4Engine::startPleRead(int32_t token) {
    const Qwen4Config &c = config_;
    const NGramHash &h = ple_.table.hash;
    const size_t heads = h.heads(), width = ple_.table.cols, first = dm_.pleHeadBegin, count = dm_.pleHeadEnd - dm_.pleHeadBegin;
    const int64_t hist[3] = {token, ple_.history[0], ple_.history[1]};
    ple_.history = {token, ple_.history[0]};
    auto rows = std::make_shared<std::vector<uint32_t>>(heads);
    h.rows(hist, rows->data());
    if (!pleRead_) pleRead_ = std::make_unique<PleRead>();
    PleRead &r = *pleRead_;
    (void)c;
    (void)heads;
    // Several reads in flight: one 4 KiB O_DIRECT read waits ~0.3 ms on the SD card, 16 in a row did not overlap layer 0.
    const size_t kReaders = std::min<size_t>(4, count);
    r.errors.assign(kReaders, std::string());
    r.threads.clear();
    for (size_t t = 0; t < kReaders; t++)
        r.threads.emplace_back([this, rows, first, count, width, t, kReaders, &r] {
            try {
                for (size_t j = t; j < count; j += kReaders) {
                    const size_t i = first + j; // the head
                    if (ple_.files.empty()) ple_.table.readRow((*rows)[i], pleRows_.data() + j * width);
                    else ple_.files[ple_.fileOfHead[i]].read((*rows)[i], pleRows_.data() + j * width);
                }
            } catch (const std::exception &e) {
                r.errors[t] = e.what();
            }
        });
}

void Qwen4Engine::finishPleRead() {
    PleRead &r = *pleRead_;
    for (std::thread &t : r.threads) t.join();
    r.threads.clear();
    for (const std::string &e : r.errors)
        if (!e.empty()) throw std::runtime_error("qwen4 engine: n-gram read: " + e);
}

void Qwen4Engine::ple(float *h) {
    const Qwen4Config &c = config_;
    const size_t d = c.hiddenSize, hcd = size_t(c.hcCount) * d, K = c.pleConvKernel, dilation = c.ngramSize;
    lap(kOther);
    finishPleRead();
    lap(kPleRead);
    if (profiling) profile_.seconds[kPleRead] += 0; // the wait only: what the read took is in pleRead_->seconds

    float *pleKey = pleKV_.data(), *pleValue = pleKV_.data() + hcd;
    products({{&ple_.key, pleKey}, {&ple_.value, pleValue}}, pleRows_.data(), 1); // this node's heads' columns only
    sync(pleKV_.data(), pleKV_.size(), kSyncOther);
    std::copy(h, h + hcd, pleQuery_.begin());
    for (size_t s = 0; s < size_t(c.hcCount); s++) {
        rmsnorm(pleKey + s * d, ple_.normKey.data() + s * d, d, c.normEps);
        rmsnorm(pleQuery_.data() + s * d, ple_.normQuery.data() + s * d, d, c.normEps);
    }
    for (size_t s = 0; s < size_t(c.hcCount); s++) {
        float g = dot(pleKey + s * d, pleQuery_.data() + s * d, d) / std::sqrt(float(d));
        g = g == 0.0f ? 0.0f : std::copysign(std::sqrt(std::max(std::fabs(g), 1e-6f)), g); // signed sqrt
        const float w = sigmoid(g);
        for (size_t j = 0; j < d; j++) pleGated_[s * d + j] = w * pleValue[j];
    }
    std::copy(pleGated_.begin(), pleGated_.end(), pleNormed_.begin());
    for (size_t s = 0; s < size_t(c.hcCount); s++) rmsnorm(pleNormed_.data() + s * d, ple_.normConv.data() + s * d, d, c.normEps);

    // dilated causal depthwise conv: tap k reads (K - 1 - k) * dilation positions back
    const size_t back = (K - 1) * dilation;
    for (size_t ch = 0; ch < hcd; ch++) {
        float sum = ple_.conv[ch * K + K - 1] * pleNormed_[ch];
        for (size_t k = 0; k + 1 < K; k++) sum += ple_.conv[ch * K + k] * ple_.convState[(k * dilation) * hcd + ch];
        pleConv_[ch] = sum;
    }
    qwen4::siluInPlace(pleConv_.data(), hcd);
    for (size_t ch = 0; ch < hcd; ch++) h[ch] += pleGated_[ch] + pleConv_[ch];
    if (back > 0) {
        std::copy(ple_.convState.begin() + hcd, ple_.convState.end(), ple_.convState.begin());
        std::copy(pleNormed_.begin(), pleNormed_.end(), ple_.convState.end() - hcd);
    }
    lap(kPle);
}

std::span<const float> Qwen4Engine::decodeOne(int32_t token, bool computeLogits) {
    require(!mesh_ || rank_ == 0, "only rank 0 feeds tokens; the other nodes call follow()");
    if (mesh_) {
        Command cmd{kDecode, token, computeLogits ? 1 : 0, 0};
        mesh_->broadcast(&cmd, sizeof cmd);
    }
    return step(token, computeLogits);
}

std::span<const float> Qwen4Engine::step(int32_t token, bool computeLogits) {
    const Qwen4Config &c = config_;
    require(token >= 0 && token < c.vocabSize, "token id " + std::to_string(token) + " out of range");
    require(position_ < options_.maxContext, "context full (" + std::to_string(options_.maxContext) +
        " positions; past indexer_budget the sparse attention is not implemented)");
    const size_t d = c.hiddenSize, hc = size_t(c.hcCount);
    if (profiling) mark_ = std::chrono::steady_clock::now();

    if (c.pleLayer >= 0) {
        require(!ple_.files.empty() || !ple_.table.shards.empty(), "no n-gram table: call useNGramFiles");
        startPleRead(token);
    }
    dequantizeRow(embed_.data, embed_.dtype, d, size_t(token), x_.data());
    for (size_t s = 0; s < hc; s++) std::copy(x_.begin(), x_.end(), h_.begin() + s * d);
    ropeTables(position_, invFreq_, cos_.data(), sin_.data());

    float inject[16];
    for (int i = 0; i < c.numLayers; i++) {
        Layer &l = layers_[i];
        if (i == c.pleLayer) ple(h_.data());

        mix(l.attnMix, h_.data(), x_.data(), inject);
        if (l.full) attention(l.attn, x_.data(), out_.data());
        else deltaNet(l.delta, x_.data(), out_.data());
        for (size_t s = 0; s < hc; s++)
            for (size_t j = 0; j < d; j++) h_[s * d + j] += out_[j] * inject[s];

        mix(l.mlpMix, h_.data(), x_.data(), inject);
        moe(l.moe, i, x_.data(), out_.data());
        for (size_t s = 0; s < hc; s++)
            for (size_t j = 0; j < d; j++) h_[s * d + j] += out_[j] * inject[s];
        lap(kOther);
    }
    position_++;
    if (profiling) profile_.tokens++;
    if (!computeLogits) return {};

    mix(finalMix_, h_.data(), x_.data(), nullptr);
    products({{&head_, logits_.data()}}, x_.data(), 1);
    lap(kHead);
    if (!mesh_) return logits_;

    // Every node holds the logits of its vocabulary slice; rank 0 collects them, or each node's best candidates.
    const size_t V = size_t(c.vocabSize), K = size_t(cluster_.topK);
    lap(kOther);
    if (K == 0 || K >= dm_.vocabL) {
        mesh_->gather(logits_.data(), dm_.vocabL * sizeof(float), rank_ == 0 ? fullLogits_.data() : nullptr);
        lap(kSyncOther);
        return rank_ == 0 ? std::span<const float>(fullLogits_) : std::span<const float>();
    }
    // a min-heap of the K largest of this slice: (logit, global id)
    struct Candidate {
        float value;
        uint32_t id;
    };
    std::vector<Candidate> best;
    best.reserve(K + 1);
    const auto lower = [](const Candidate &a, const Candidate &b) { return a.value > b.value || (a.value == b.value && a.id < b.id); }; // heap top = the worst
    float floor = -INFINITY;
    for (size_t i = 0; i < dm_.vocabL; i++) {
        const float v = logits_[i];
        if (best.size() == K && !(v > floor)) continue;
        best.push_back({v, uint32_t(dm_.vocabBegin + i)});
        std::push_heap(best.begin(), best.end(), lower);
        if (best.size() > K) {
            std::pop_heap(best.begin(), best.end(), lower);
            best.pop_back();
        }
        if (best.size() == K) floor = best.front().value;
    }
    std::vector<Candidate> all(K * size_t(nodes_));
    mesh_->gather(best.data(), K * sizeof(Candidate), rank_ == 0 ? all.data() : nullptr);
    lap(kSyncOther);
    if (rank_ != 0) return {};
    std::fill(fullLogits_.begin(), fullLogits_.end(), -INFINITY);
    for (const Candidate &cand : all) fullLogits_[cand.id] = cand.value;
    (void)V;
    return fullLogits_;
}

std::span<const float> Qwen4Engine::forward(std::span<const int32_t> tokens, Logits logits) {
    const size_t n = tokens.size(), vocab = size_t(config_.vocabSize);
    require(n > 0 && n <= size_t(options_.batch), "batch of " + std::to_string(n) + " tokens");
    require(size_t(position_) + n <= size_t(options_.maxContext), "context full (" + std::to_string(options_.maxContext) + " positions)");
    if (logits == Logits::All) {
        allLogits_.resize(n * vocab);
        for (size_t t = 0; t < n; t++) {
            const std::span<const float> l = decodeOne(tokens[t], true);
            std::copy(l.begin(), l.end(), allLogits_.begin() + t * vocab);
        }
        return allLogits_;
    }
    std::span<const float> last;
    for (size_t t = 0; t < n; t++) last = decodeOne(tokens[t], logits == Logits::Last && t + 1 == n);
    return last;
}

} // namespace pi
