// pim-convert <hf-model-folder> <out.pim> [--dtype bf16|f16|f32]
//
// Copies a Hugging Face model (config.json + safetensors) into one .pim file. Matrices take --dtype
// (default bf16, lossless for bf16 checkpoints); vectors and other small tensors are always f32.

#include "json.hpp"
#include "model_file.hpp"
#include "safetensors.hpp"
#include "strings.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <string>

using namespace pi;

static constexpr uint64_t kSmallTensor = 65536;

static DType targetDType(const SourceTensor &t, DType matrixType) {
    return t.shape.size() >= 2 && t.numel() >= kSmallTensor ? matrixType : DType::F32;
}

int main(int argc, char **argv) {
    std::string folder, outPath;
    DType matrixType = DType::BF16;
    try {
        for (int i = 1; i < argc; i++) {
            const std::string arg = argv[i];
            if (arg == "--dtype" && i + 1 < argc) matrixType = parseDType(argv[++i]);
            else if (folder.empty()) folder = arg;
            else if (outPath.empty()) outPath = arg;
            else throw std::runtime_error("unexpected argument: " + arg);
        }
        if (folder.empty() || outPath.empty()) {
            std::fprintf(stderr, "usage: pim-convert <hf-model-folder> <out.pim> [--dtype bf16|f16|f32]\n");
            return 2;
        }

        const std::string configText = readTextFile((std::filesystem::path(folder) / "config.json").string());
        const json::Value config = json::parse(configText);
        const SafeTensorsModel source(folder);

        std::vector<const SourceTensor *> order;
        for (const SourceTensor &t : source.tensors()) order.push_back(&t);
        std::sort(order.begin(), order.end(),
            [](const SourceTensor *a, const SourceTensor *b) { return naturalLess(a->name, b->name); });

        std::vector<TensorPlan> plans;
        uint64_t totalBytes = 0;
        for (const SourceTensor *t : order) {
            const DType dtype = targetDType(*t, matrixType);
            plans.push_back(TensorPlan{t->name, dtype, t->shape, [t, dtype](uint8_t *dst) {
                convertDType(t->data, t->dtype, dst, dtype, t->numel());
            }});
            totalBytes += t->numel() * dtypeSize(dtype);
        }

        const json::Value *modelType = config.find("model_type");
        std::printf("%s: %zu tensors, %.2f GB as %s\n", modelType ? modelType->asString().c_str() : "model",
            plans.size(), double(totalBytes) / 1e9, dtypeName(matrixType));
        writeModelFile(outPath, configText, plans, [](size_t done, size_t total) {
            std::printf("\r%zu/%zu", done, total);
            std::fflush(stdout);
        });
        std::printf("\nwrote %s\n", outPath.c_str());
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "\nerror: %s\n", e.what());
        return 1;
    }
}
