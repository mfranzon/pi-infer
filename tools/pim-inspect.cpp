// pim-inspect <model.pim> [--list] [--verify <hf-model-folder>]
//
// Prints what a .pim file holds. --verify checks every tensor against the Hugging Face source:
// same names, same shapes, and the same bytes after the same dtype conversion; and every embedded
// file against the file of the same name in the folder.

#include "model_file.hpp"
#include "safetensors.hpp"

#include "mapped_file.hpp"

#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

using namespace pi;

static std::string shapeText(const std::vector<uint64_t> &shape) {
    std::string s = "[";
    for (size_t i = 0; i < shape.size(); i++) s += (i ? ", " : "") + std::to_string(shape[i]);
    return s + "]";
}

static int verify(const ModelFile &model, const std::string &folder) {
    const SafeTensorsModel source(folder);
    size_t failures = 0;
    std::vector<uint8_t> expected;
    for (const SourceTensor &s : source.tensors()) {
        const TensorInfo *t = model.find(s.name);
        if (!t) {
            std::printf("MISSING  %s\n", s.name.c_str());
            failures++;
            continue;
        }
        if (t->shape != s.shape) {
            std::printf("SHAPE    %s: %s vs %s\n", s.name.c_str(), shapeText(t->shape).c_str(),
                shapeText(s.shape).c_str());
            failures++;
            continue;
        }
        expected.resize(t->nbytes);
        convertDType(s.data, s.dtype, expected.data(), t->dtype, s.numel());
        if (std::memcmp(expected.data(), model.data(*t), t->nbytes) != 0) {
            std::printf("DATA     %s\n", s.name.c_str());
            failures++;
        }
    }
    for (const auto &[name, bytes] : model.files()) {
        if (readTextFile((std::filesystem::path(folder) / name).string()) != bytes) {
            std::printf("FILE     %s\n", name.c_str());
            failures++;
        }
    }
    if (model.tensors().size() != source.tensors().size()) {
        std::printf("COUNT    %zu tensors in the model, %zu in the source\n", model.tensors().size(),
            source.tensors().size());
        failures++;
    }
    if (failures) {
        std::printf("verify: %zu problems\n", failures);
        return 1;
    }
    std::printf("verify: all %zu tensors and %zu files match %s\n", source.tensors().size(), model.files().size(),
        folder.c_str());
    return 0;
}

int main(int argc, char **argv) {
    std::string path, verifyFolder;
    bool list = false;
    for (int i = 1; i < argc; i++) {
        const std::string arg = argv[i];
        if (arg == "--list") list = true;
        else if (arg == "--verify" && i + 1 < argc) verifyFolder = argv[++i];
        else if (path.empty()) path = arg;
        else path.clear(), i = argc;
    }
    if (path.empty()) {
        std::fprintf(stderr, "usage: pim-inspect <model.pim> [--list] [--verify <hf-model-folder>]\n");
        return 2;
    }
    try {
        const ModelFile model(path);
        uint64_t dataBytes = 0;
        for (const TensorInfo &t : model.tensors()) dataBytes += t.nbytes;
        const json::Value *modelType = model.config().find("model_type");
        std::printf("%s: %s, %zu tensors, %.2f GB of weights, %.2f GB file\n", path.c_str(),
            modelType ? modelType->asString().c_str() : "?", model.tensors().size(), double(dataBytes) / 1e9,
            double(model.fileSize()) / 1e9);
        for (const auto &[name, bytes] : model.files()) std::printf("  file  %-24s %zu bytes\n", name.c_str(), bytes.size());
        if (list) {
            for (const TensorInfo &t : model.tensors())
                std::printf("  %-5s %-22s %s\n", dtypeName(t.dtype), shapeText(t.shape).c_str(), t.name.c_str());
        }
        return verifyFolder.empty() ? 0 : verify(model, verifyFolder);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
