// pim-inspect <model.pim> [--list] [--verify <hf-model-folder>]
//
// Prints what a .pim file holds. --verify checks every tensor against the Hugging Face source:
// same names, same shapes, and the same bytes after the same dtype conversion (q8 and q4: dequantized,
// within an RMS error that only a packing bug exceeds); and every embedded file against the file of the
// same name in the folder (an embedded chat_template.jinja the folder lacks: against tokenizer_config.json's
// chat_template, where pim-convert took it from).

#include "json.hpp"
#include "model_file.hpp"
#include "quant.hpp"
#include "safetensors.hpp"

#include "mapped_file.hpp"

#include <cmath>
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

// RMS of (dequantized - source) relative to the RMS of the source.
static double quantizationError(const SourceTensor &s, const TensorInfo &t, const ModelFile &model) {
    const size_t rows = t.shape[0], cols = t.shape[1];
    std::vector<float> source(kQuantRows * cols), dequantized(kQuantRows * cols);
    double err = 0, norm = 0;
    for (size_t g = 0; g < rows / kQuantRows; g++) {
        convertDType(s.data + g * kQuantRows * cols * dtypeSize(s.dtype), s.dtype, source.data(), DType::F32, source.size());
        dequantizeRowGroup(model.data(t), t.dtype, cols, g, dequantized.data());
        for (size_t i = 0; i < source.size(); i++) {
            const double e = double(dequantized[i]) - source[i];
            err += e * e;
            norm += double(source[i]) * source[i];
        }
    }
    return norm > 0 ? std::sqrt(err / norm) : std::sqrt(err);
}

static int verify(const ModelFile &model, const std::string &folder) {
    const SafeTensorsModel source(folder);
    size_t failures = 0;
    std::vector<uint8_t> expected;
    double worst[2] = {0, 0}; // q8, q4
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
        if (isQuantized(t->dtype)) {
            // q4 with 16 levels: ~10% RMS; q8: ~0.5%
            const double err = quantizationError(s, *t, model), limit = t->dtype == DType::Q4 ? 0.2 : 0.02;
            if (err > limit) {
                std::printf("DATA     %s: %s error %.3f of RMS\n", s.name.c_str(), dtypeName(t->dtype), err);
                failures++;
            }
            worst[t->dtype == DType::Q4] = std::max(worst[t->dtype == DType::Q4], err);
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
        const std::filesystem::path p = std::filesystem::path(folder) / name;
        std::string text;
        if (name == "chat_template.jinja" && !std::filesystem::exists(p)) {
            const json::Value config = json::parse(readTextFile((std::filesystem::path(folder) / "tokenizer_config.json").string()));
            text = config["chat_template"].asString();
        } else {
            text = readTextFile(p.string());
        }
        if (text != bytes) {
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
    if (worst[0] > 0 || worst[1] > 0)
        std::printf("        worst quantization error (RMS, relative): q8 %.4f, q4 %.4f\n", worst[0], worst[1]);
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
