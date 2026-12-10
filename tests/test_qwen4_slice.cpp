#include "quant.hpp"
#include "qwen4_slice.hpp"
#include "test.hpp"

#include <cmath>
#include <random>

using namespace pi;

static Qwen4Config realConfig() {
    Qwen4Config c;
    c.vocabSize = 248320, c.hiddenSize = 2048, c.numLayers = 40;
    c.numHeads = 16, c.numKvHeads = 2, c.headDim = 256;
    c.linearKeyHeads = 16, c.linearValueHeads = 32, c.linearKeyDim = 128, c.linearValueDim = 128, c.linearConvKernel = 4;
    c.sharedIntermediate = 512;
    c.pleLayer = 1, c.pleEmbedDim = 2048, c.ngramSize = 3, c.headsPerNgram = 8;
    return c;
}

// Over the nodes, every row (or column) of a tensor is kept by exactly one node, or by every node when it is whole.
TEST(qwen4_slices_partition) {
    const Qwen4Config c = realConfig();
    const std::string L = "model.language_model.layers.3.";
    const std::string ple = qwen4PlePrefix(c);
    struct T {
        std::string name;
        size_t rows, cols;
        bool byRows;
    };
    const std::vector<T> tensors = {{"lm_head.weight", 248320, 2048, true}, {L + "self_attn.q_proj.weight", 8192, 2048, true},
        {L + "self_attn.o_proj.weight", 2048, 4096, false}, {L + "linear_attn.in_proj_qkv.weight", 8192, 2048, true},
        {L + "linear_attn.in_proj_z.weight", 4096, 2048, true}, {L + "linear_attn.in_proj_b.weight", 32, 2048, true},
        {L + "linear_attn.out_proj.weight", 2048, 4096, false}, {L + "mlp.shared_expert.gate_proj.weight", 512, 2048, true},
        {L + "mlp.shared_expert.down_proj.weight", 2048, 512, false}, {ple + "key_proj.weight", 8192, 2048, false},
        {L + "linear_attn.conv1d.weight", 8192, 4, true}, {L + "linear_attn.A_log", 32, 1, true}};
    for (int nodes : {1, 2, 4}) {
        for (const T &t : tensors) {
            std::vector<int> seen(t.byRows ? t.rows : t.cols, 0);
            for (int rank = 0; rank < nodes; rank++) {
                const TensorSlice s = Qwen4Slicer(c, rank, nodes).of(t.name);
                if (nodes == 1) {
                    CHECK(s.whole());
                    seen.assign(seen.size(), 1);
                } else if (t.byRows) {
                    CHECK(s.c0 == 0 && s.c1 == SIZE_MAX);
                    for (const Range &r : s.rows)
                        for (size_t i = r.begin; i < r.end; i++) seen[i]++;
                } else {
                    CHECK(s.rows.empty());
                    for (size_t i = s.c0; i < (s.c1 == SIZE_MAX ? t.cols : s.c1); i++) seen[i]++;
                }
            }
            bool once = true;
            for (int v : seen) once = once && v == 1;
            if (!once) std::printf("  not a partition over %d nodes: %s\n", nodes, t.name.c_str());
            CHECK(once);
        }
        CHECK(Qwen4Slicer(c, 0, nodes).of(L + "mlp.gate.weight").whole()); // the router is replicated
    }
    CHECK_THROWS(Qwen4Slicer(c, 0, 3));
}

TEST(qwen4_slice_matrix) {
    std::mt19937 rng(7);
    std::normal_distribution<float> normal;
    const size_t rows = 24, cols = 128;
    std::vector<float> w(rows * cols);
    for (float &v : w) v = normal(rng);
    for (DType dtype : {DType::Q4, DType::Q8}) {
        std::vector<uint8_t> full(quantizedBytes(dtype, rows, cols));
        quantizeMatrix(w.data(), rows, cols, dtype, full.data());
        TensorSlice s;
        s.rows = {{4, 8}, {16, 24}};
        s.c0 = 32, s.c1 = 96;
        std::vector<uint8_t> part(sliceBytes(dtype, rows, cols, s));
        CHECK(part.size() == quantizedBytes(dtype, 12, 64));
        sliceMatrix(dtype, full.data(), rows, cols, s, part.data());
        bool equal = true;
        std::vector<float> a(cols), b(64);
        const size_t kept[] = {4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23};
        for (size_t i = 0; i < 12; i++) {
            dequantizeRow(full.data(), dtype, cols, kept[i], a.data());
            dequantizeRow(part.data(), dtype, 64, i, b.data());
            for (size_t j = 0; j < 64; j++) equal = equal && a[32 + j] == b[j];
        }
        CHECK(equal);
    }
    // a low-bit format can be cut by rows, not by columns
    std::vector<uint8_t> q3(quantizedBytes(DType::Q3K, rows, 256)), part;
    std::vector<float> w3(rows * 256, 0.5f);
    quantizeMatrix(w3.data(), rows, 256, DType::Q3K, q3.data());
    TensorSlice byRows;
    byRows.rows = {{8, 16}};
    part.resize(sliceBytes(DType::Q3K, rows, 256, byRows));
    sliceMatrix(DType::Q3K, q3.data(), rows, 256, byRows, part.data());
    CHECK(std::memcmp(part.data(), q3.data() + 2 * rowGroupBytes(DType::Q3K, 256), part.size()) == 0);
    TensorSlice byCols;
    byCols.c0 = 0, byCols.c1 = 32;
    CHECK_THROWS(sliceMatrix(DType::Q3K, q3.data(), rows, 256, byCols, part.data()));
    // f32 vectors as matrices of one column
    const std::vector<float> v = {0, 1, 2, 3, 4, 5, 6, 7};
    TensorSlice vs;
    vs.rows = {{2, 4}, {6, 8}};
    std::vector<float> out(4);
    sliceMatrix(DType::F32, reinterpret_cast<const uint8_t *>(v.data()), 8, 1, vs, reinterpret_cast<uint8_t *>(out.data()));
    CHECK((out == std::vector<float>{2, 3, 6, 7}));
}
