// pim-slice <full.pim> <out-prefix> [--placement plans/placement.json] [--nodes 4] [--node K]
//
// Writes node K's own model file of a Qwen4 .pim made by pim-convert (docs/PLAN.md 9.5): <out-prefix>-node<K>.pim holds
// only what node K of N keeps (src/qwen4_slice.hpp): its slices of the split tensors, the tensors every node
// replicates, and its own routed experts under the placement. The tensors keep their names, so the engine loads the
// file as it loads the whole model, and a small embedded file, pim-node.json, says whose it is. The experts must be
// per-expert tensors (pim-convert --experts-plan). Without --node every node's file is written, one after the other.
#include "model_file.hpp"
#include "qwen4_slice.hpp"
#include "quant.hpp"

#include <cstdio>
#include <cstring>
#include <string>

using namespace pi;

int main(int argc, char **argv) {
    std::string in, prefix, placementPath = "plans/placement.json";
    int nodes = 4, only = -1;
    try {
        for (int i = 1; i < argc; i++) {
            const std::string a = argv[i];
            if (a == "--placement" && i + 1 < argc) placementPath = argv[++i];
            else if (a == "--nodes" && i + 1 < argc) nodes = std::stoi(argv[++i]);
            else if (a == "--node" && i + 1 < argc) only = std::stoi(argv[++i]);
            else if (in.empty()) in = a;
            else if (prefix.empty()) prefix = a;
            else throw std::runtime_error("unexpected argument: " + a);
        }
        if (in.empty() || prefix.empty()) {
            std::fprintf(stderr, "usage: pim-slice <full.pim> <out-prefix> [--placement plans/placement.json] [--nodes 4] [--node K]\n");
            return 2;
        }
        if (only >= nodes) throw std::runtime_error("--node must be below --nodes");
        const ModelFile model(in);
        const Qwen4Config config = Qwen4Config::fromJson(model.config());
        const ExpertPlacement placement = ExpertPlacement::load(placementPath);
        for (int node = 0; node < nodes; node++) {
            if (only >= 0 && node != only) continue;
            const Qwen4Slicer slicer(config, node, nodes);
            std::vector<EmbeddedFile> files;
            for (const auto &[name, content] : model.files()) files.push_back({name, std::string(content)});
            files.push_back({"pim-node.json", "{\"rank\": " + std::to_string(node) + ", \"nodes\": " + std::to_string(nodes) + "}"});
            std::vector<TensorPlan> plans;
            uint64_t bytes = 0, experts = 0;
            for (const TensorInfo &t : model.tensors()) {
                const std::string tag = ".experts.";
                const size_t at = t.name.find(tag);
                if (at != std::string::npos) {
                    const size_t digit = at + tag.size();
                    if (digit >= t.name.size() || t.name[digit] < '0' || t.name[digit] > '9')
                        throw std::runtime_error(t.name + ": fused expert tensors are not supported, convert with --experts-plan");
                    const int layer = std::stoi(t.name.substr(t.name.find(".layers.") + 8)), expert = std::stoi(t.name.substr(digit));
                    if (!placement.owns(layer, expert, node, nodes)) continue;
                    experts += t.nbytes;
                }
                const TensorSlice slice = slicer.of(t.name);
                const uint8_t *src = t.data;
                if (slice.whole()) {
                    plans.push_back({t.name, t.dtype, t.shape, [src, n = t.nbytes](uint8_t *dst) { std::memcpy(dst, src, n); }});
                    bytes += t.nbytes;
                    continue;
                }
                const size_t cols = slice.viewCols ? slice.viewCols : size_t(t.shape.back()), rows = size_t(t.numel()) / cols;
                const std::vector<uint64_t> shape = slice.viewCols ? std::vector<uint64_t>{slice.rowCount(rows) * slice.colCount(cols)}
                                                                   : std::vector<uint64_t>{slice.rowCount(rows), slice.colCount(cols)};
                if (!slice.viewCols && t.shape.size() != 2) throw std::runtime_error(t.name + ": cannot slice a tensor of rank " + std::to_string(t.shape.size()));
                const DType dtype = t.dtype;
                plans.push_back({t.name, dtype, shape, [=](uint8_t *dst) { sliceMatrix(dtype, src, rows, cols, slice, dst); }});
                bytes += tensorBytes(dtype, shape);
            }
            const std::string path = prefix + "-node" + std::to_string(node) + ".pim";
            std::printf("%s: %zu tensors, %.3f GB (experts %.3f GB)\n", path.c_str(), plans.size(), double(bytes) / 1e9, double(experts) / 1e9);
            writeModelFile(path, files, plans, [](size_t done, size_t total) {
                std::printf("\r%zu/%zu", done, total);
                std::fflush(stdout);
            });
            std::printf("\n");
        }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "\nerror: %s\n", e.what());
        return 1;
    }
}
