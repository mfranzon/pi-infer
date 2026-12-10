#include "qwen4_slice.hpp"
#include "json.hpp"
#include "quant.hpp"

#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace pi {

namespace {

void require(bool ok, const std::string &what) {
    if (!ok) throw std::runtime_error("qwen4 slice: " + what);
}

const std::string kPrefix = "model.language_model.";

} // namespace

size_t TensorSlice::rowCount(size_t fullRows) const {
    if (rows.empty()) return fullRows;
    size_t n = 0;
    for (const Range &r : rows) n += r.end - r.begin;
    return n;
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

bool ExpertPlacement::owns(int layer, int expert, int rank, int nodes) const {
    if (nodes == 1) return true;
    return int(nodeOf[size_t(layer)][size_t(expert)]) * nodes / 4 == rank;
}

Qwen4Slicer::Qwen4Slicer(const Qwen4Config &config, int rank, int nodes) : c_(config), rank_(rank), nodes_(nodes) {
    require(nodes == 1 || nodes == 2 || nodes == 4, "a cluster has 1, 2 or 4 nodes");
    require(rank >= 0 && rank < nodes, "rank out of range");
    const size_t N = size_t(nodes), r = size_t(rank), hd = c_.headDim;
    require(size_t(c_.linearKeyHeads) % N == 0 && size_t(c_.linearValueHeads) % N == 0 && size_t(c_.numHeads) % N == 0 &&
            size_t(c_.sharedIntermediate) % (32 * N) == 0 && size_t(c_.vocabSize) % (4 * N) == 0 && size_t(c_.pleEmbedDim) % (32 * N) == 0,
        "the model's heads and widths do not split over " + std::to_string(N) + " nodes");
    Dims &m = dims_;
    m.nkL = size_t(c_.linearKeyHeads) / N, m.nvL = size_t(c_.linearValueHeads) / N;
    m.keyDimL = m.nkL * c_.linearKeyDim, m.valueDimL = m.nvL * c_.linearValueDim, m.channelsL = 2 * m.keyDimL + m.valueDimL;
    m.headsL = size_t(c_.numHeads) / N, m.headBegin = r * m.headsL;
    const size_t group = size_t(c_.numHeads) / size_t(c_.numKvHeads);
    m.kvBegin = m.headBegin / group, m.kvLocal = (m.headBegin + m.headsL - 1) / group + 1 - m.kvBegin;
    m.kvDimL = m.kvLocal * hd, m.qDimL = m.headsL * hd;
    m.sharedL = size_t(c_.sharedIntermediate) / N, m.sharedBegin = r * m.sharedL;
    m.vocabL = size_t(c_.vocabSize) / N, m.vocabBegin = r * m.vocabL;
    m.pleCols = size_t(c_.pleEmbedDim) / N;
    if (c_.pleLayer >= 0) {
        const size_t heads = size_t(c_.ngramSize - 1) * size_t(c_.headsPerNgram);
        require(heads % N == 0, "the n-gram table's heads do not split over the nodes");
        m.pleHeadBegin = r * heads / N, m.pleHeadEnd = (r + 1) * heads / N;
    }
}

TensorSlice Qwen4Slicer::of(const std::string &name) const {
    TensorSlice s;
    if (nodes_ == 1) return s;
    const Dims &m = dims_;
    const size_t r = size_t(rank_), hd = size_t(c_.headDim);
    const size_t keyDim = size_t(c_.linearKeyHeads) * c_.linearKeyDim;
    const auto rows = [&](size_t a, size_t b) { s.rows = {{a, b}}; };
    const auto cols = [&](size_t a, size_t b) { s.c0 = a, s.c1 = b; };
    if (name == "lm_head.weight") {
        rows(m.vocabBegin, m.vocabBegin + m.vocabL);
        return s;
    }
    if (c_.pleLayer >= 0) {
        const std::string p = qwen4PlePrefix(c_);
        if (name == p + "key_proj.weight" || name == p + "value_proj.weight") {
            cols(r * m.pleCols, (r + 1) * m.pleCols);
            return s;
        }
    }
    if (name.rfind(kPrefix + "layers.", 0) != 0) return s;
    const size_t dot = name.find('.', kPrefix.size() + 7);
    if (dot == std::string::npos) return s;
    const std::string rest = name.substr(dot + 1);
    if (rest == "self_attn.q_proj.weight") rows(m.headBegin * 2 * hd, (m.headBegin + m.headsL) * 2 * hd);
    else if (rest == "self_attn.k_proj.weight" || rest == "self_attn.v_proj.weight") rows(m.kvBegin * hd, (m.kvBegin + m.kvLocal) * hd);
    else if (rest == "self_attn.o_proj.weight") cols(m.headBegin * hd, (m.headBegin + m.headsL) * hd);
    else if (rest == "linear_attn.in_proj_qkv.weight" || rest == "linear_attn.conv1d.weight") {
        const size_t k0 = r * m.keyDimL, v0 = r * m.valueDimL;
        s.rows = {{k0, k0 + m.keyDimL}, {keyDim + k0, keyDim + k0 + m.keyDimL}, {2 * keyDim + v0, 2 * keyDim + v0 + m.valueDimL}};
        if (rest == "linear_attn.conv1d.weight") s.viewCols = size_t(c_.linearConvKernel);
    }
    else if (rest == "linear_attn.in_proj_z.weight") rows(r * m.valueDimL, (r + 1) * m.valueDimL);
    else if (rest == "linear_attn.in_proj_b.weight" || rest == "linear_attn.in_proj_a.weight") rows(r * m.nvL, (r + 1) * m.nvL);
    else if (rest == "linear_attn.A_log" || rest == "linear_attn.dt_bias") {
        rows(r * m.nvL, (r + 1) * m.nvL);
        s.viewCols = 1;
    }
    else if (rest == "linear_attn.out_proj.weight") cols(r * m.valueDimL, (r + 1) * m.valueDimL);
    else if (rest == "mlp.shared_expert.gate_proj.weight" || rest == "mlp.shared_expert.up_proj.weight") rows(m.sharedBegin, m.sharedBegin + m.sharedL);
    else if (rest == "mlp.shared_expert.down_proj.weight") cols(m.sharedBegin, m.sharedBegin + m.sharedL);
    return s;
}

uint64_t sliceBytes(DType dtype, size_t rows, size_t cols, const TensorSlice &slice) {
    const size_t newRows = slice.rowCount(rows), newCols = slice.colCount(cols);
    return tensorBytes(dtype, {newRows, newCols});
}

void sliceMatrix(DType dtype, const uint8_t *src, size_t rows, size_t cols, const TensorSlice &slice, uint8_t *dst) {
    const size_t c0 = slice.c0, c1 = slice.c1 == SIZE_MAX ? cols : slice.c1;
    require(c0 <= c1 && c1 <= cols, "slice outside the matrix");
    const std::vector<Range> all = {{0, rows}};
    const std::vector<Range> &ranges = slice.rows.empty() ? all : slice.rows;
    for (const Range &r : ranges) require(r.begin <= r.end && r.end <= rows, "slice outside the matrix");
    if (!isQuantized(dtype)) {
        const size_t e = dtypeSize(dtype);
        for (const Range &r : ranges)
            for (size_t row = r.begin; row < r.end; row++, dst += (c1 - c0) * e) std::memcpy(dst, src + (row * cols + c0) * e, (c1 - c0) * e);
        return;
    }
    const bool whole = c0 == 0 && c1 == cols;
    require(whole || dtype == DType::Q4 || dtype == DType::Q8, std::string("columns of a ") + dtypeName(dtype) + " matrix cannot be cut");
    require(c0 % 32 == 0 && c1 % 32 == 0, "column slice not a multiple of 32");
    const size_t group = rowGroupBytes(dtype, cols), newGroup = rowGroupBytes(dtype, c1 - c0);
    const size_t qb = quantBlockBytes(dtype), blocks = cols / 32, nb = (c1 - c0) / 32, b0 = c0 / 32;
    for (const Range &r : ranges) {
        require(r.begin % 4 == 0 && r.end % 4 == 0, "row slice not a multiple of 4");
        for (size_t g = r.begin / 4; g < r.end / 4; g++, dst += newGroup) {
            const uint8_t *s = src + g * group;
            if (whole) {
                std::memcpy(dst, s, group);
            } else {
                std::memcpy(dst, s + b0 * qb, nb * qb);                         // the blocks' quants
                std::memcpy(dst + nb * qb, s + blocks * qb + b0 * 8, nb * 8);   // their scales: 4 f16 each
            }
        }
    }
}

} // namespace pi
