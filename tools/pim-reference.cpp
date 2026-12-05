// pim-reference <model.pim> --check <reference.json> [--tolerance T] [--ngram <files>]
// pim-reference <model.pim> <prompt> [--tokens N] [--kernels] [--ngram <files>]
//
// Runs the f32 reference forward pass (src/model.hpp: LFM3 or Qwen3). --check compares it with what HF
// transformers computed (tools/gen-reference.py): logits at the recorded positions, the log-sum-exp over the whole
// vocabulary, the greedy continuation, and each layer's output. Otherwise it greedily continues a
// prompt (chat formatting is the caller's: write <|im_start|>... yourself). --kernels runs quantized
// products through the decode kernels (src/kernels.hpp). --ngram (Qwen4) reads the n-gram table from the
// comma-separated files pim-convert --ngram wrote, instead of the model file.

#include "mapped_file.hpp"
#include "model.hpp"
#include "qwen4.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>

using namespace pi;

static std::vector<std::string> ngramFiles; // --ngram

static std::unique_ptr<ReferenceModel> makeReference(const ModelFile &model) {
    std::unique_ptr<ReferenceModel> ref = createReference(model);
    if (!ngramFiles.empty()) {
        auto *qwen4 = dynamic_cast<Qwen4Reference *>(ref.get());
        if (!qwen4) throw std::runtime_error("--ngram is for Qwen4 models");
        qwen4->useNGramFiles(ngramFiles);
    }
    return ref;
}

static int32_t argmax(const std::vector<float> &v) {
    return static_cast<int32_t>(std::max_element(v.begin(), v.end()) - v.begin());
}

static double logSumExp(const std::vector<float> &v) {
    const double m = *std::max_element(v.begin(), v.end());
    double s = 0;
    for (float x : v) s += std::exp(double(x) - m);
    return m + std::log(s);
}

static std::vector<int32_t> ids(const json::Value &array) {
    std::vector<int32_t> out;
    for (const json::Value &v : array.asArray()) out.push_back(static_cast<int32_t>(v.asInt()));
    return out;
}

static int check(const ModelFile &model, const std::string &path, double tolerance) {
    const json::Value reference = json::parse(readTextFile(path));
    const std::unique_ptr<ReferenceModel> model_ = makeReference(model);
    ReferenceModel &ref = *model_;
    size_t failures = 0, tokens = 0;
    double worst = 0, seconds = 0;
    const auto fail = [&](const std::string &what) {
        std::printf("FAIL %s\n", what.c_str());
        failures++;
    };

    const json::Value::Array &cases = reference["cases"].asArray();
    for (size_t c = 0; c < cases.size(); c++) {
        const json::Value &cs = cases[c];
        const std::vector<int32_t> prompt = ids(cs["ids"]);
        const json::Value::Array &positions = cs["positions"].asArray();
        const json::Value *layers = cs.find("layers");

        std::vector<float> layerRms(ref.numLayers()), layerFirst(size_t(ref.numLayers()) * 8);
        ref.onLayerOutput = [&](int layer, std::span<const float> x) {
            double s = 0;
            for (float v : x) s += double(v) * v;
            layerRms[layer] = static_cast<float>(std::sqrt(s / double(x.size())));
            std::copy(x.begin(), x.begin() + 8, layerFirst.begin() + layer * 8);
        };

        ref.reset();
        size_t next = 0;
        double caseWorst = 0;
        std::vector<float> logits;
        const auto start = std::chrono::steady_clock::now();
        for (size_t i = 0; i < prompt.size(); i++) {
            const bool wanted = next < positions.size() && positions[next]["pos"].asInt() == int64_t(i);
            logits = ref.forward(prompt[i], wanted || i + 1 == prompt.size());
            if (!wanted) continue;
            const json::Value &p = positions[next++];
            const std::vector<int32_t> pIds = ids(p["ids"]);
            const json::Value::Array &expected = p["logits"].asArray();
            double diff = 0;
            for (size_t k = 0; k < pIds.size(); k++)
                diff = std::max(diff, std::fabs(double(logits[pIds[k]]) - expected[k].asNumber()));
            diff = std::max(diff, std::fabs(logSumExp(logits) - p["logsumexp"].asNumber()));
            caseWorst = std::max(caseWorst, diff);
            if (diff > tolerance) fail("case " + std::to_string(c) + " position " + std::to_string(i) +
                                       ": logits differ by " + std::to_string(diff));
            // the top token must agree unless HF's top two are closer than the tolerance
            const double gap = expected[0].asNumber() - expected[1].asNumber();
            if (argmax(logits) != pIds[0] && gap > tolerance)
                fail("case " + std::to_string(c) + " position " + std::to_string(i) + ": argmax " +
                     std::to_string(argmax(logits)) + ", HF " + std::to_string(pIds[0]));
        }
        tokens += prompt.size();

        if (layers) {
            for (int l = 0; l < ref.numLayers(); l++) {
                const json::Value &e = (*layers)[l];
                double rel = std::fabs(layerRms[l] - e["rms"].asNumber()) / e["rms"].asNumber();
                for (int j = 0; j < 8; j++)
                    rel = std::max(rel, std::fabs(layerFirst[l * 8 + j] - e["first"][j].asNumber()) / e["rms"].asNumber());
                if (rel > 1e-3) fail("case " + std::to_string(c) + " layer " + std::to_string(l) +
                                     ": output differs by " + std::to_string(rel) + " of its RMS");
            }
        }
        ref.onLayerOutput = nullptr;

        if (const json::Value *greedy = cs.find("greedy")) {
            const std::vector<int32_t> expected = ids(*greedy);
            std::vector<int32_t> got;
            for (size_t i = 0; i < expected.size(); i++) {
                got.push_back(argmax(logits));
                if (i + 1 < expected.size()) logits = ref.forward(got.back());
            }
            tokens += expected.size() - 1;
            if (got != expected) {
                std::string g, e;
                for (size_t i = 0; i < got.size(); i++) g += " " + std::to_string(got[i]), e += " " + std::to_string(expected[i]);
                fail("case " + std::to_string(c) + " greedy:" + g + "\n  HF:" + e);
            }
        }
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        seconds += s;
        worst = std::max(worst, caseWorst);
        std::printf("case %zu: %zu tokens, max logit difference %.2e, %.1f s\n", c, prompt.size(), caseWorst, s);
    }
    std::printf("%zu cases, %zu failures; max logit difference %.2e (tolerance %.0e); %.2f tokens/s\n", cases.size(),
        failures, worst, tolerance, double(tokens) / seconds);
    return failures ? 1 : 0;
}

static int generate(const ModelFile &model, const std::string &text, int count, bool kernels) {
    const Tokenizer tok = Tokenizer::fromJsonText(model.file("tokenizer.json"));
    const std::unique_ptr<ReferenceModel> model_ = makeReference(model);
    ReferenceModel &ref = *model_;
    ref.useKernels = kernels;
    const std::vector<int32_t> prompt = tok.encode(text);
    std::vector<float> logits;
    for (size_t i = 0; i < prompt.size(); i++) logits = ref.forward(prompt[i], i + 1 == prompt.size());
    const auto start = std::chrono::steady_clock::now();
    int forwards = 0; // timed: forward passes of generated tokens
    for (int i = 0; i < count; i++) {
        const int32_t next = argmax(logits);
        const std::string &bytes = tok.tokenBytes(next);
        std::fwrite(bytes.data(), 1, bytes.size(), stdout);
        std::fflush(stdout);
        if ((tok.isSpecial(next) && (bytes == "<|im_end|>" || bytes == "<|endoftext|>")) || i + 1 == count) break;
        logits = ref.forward(next);
        forwards++;
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::fprintf(stderr, "\n%zu prompt tokens, %d generated, %.2f tokens/s generating\n", prompt.size(), forwards + 1,
        forwards / s);
    return 0;
}

int main(int argc, char **argv) {
    std::string modelPath, checkPath, prompt;
    double tolerance = 2e-3; // f32 vs HF f32 measured 3e-4 at logits ~25
    int count = 32;
    bool kernels = false;
    for (int i = 1; i < argc; i++) {
        const std::string arg = argv[i];
        if (arg == "--check" && i + 1 < argc) checkPath = argv[++i];
        else if (arg == "--tolerance" && i + 1 < argc) tolerance = std::stod(argv[++i]);
        else if (arg == "--tokens" && i + 1 < argc) count = std::stoi(argv[++i]);
        else if (arg == "--kernels") kernels = true;
        else if (arg == "--ngram" && i + 1 < argc) {
            std::string list = argv[++i];
            for (size_t start = 0, comma; start <= list.size(); start = comma + 1) {
                comma = std::min(list.find(',', start), list.size());
                if (comma > start) ngramFiles.push_back(list.substr(start, comma - start));
            }
        }
        else if (modelPath.empty()) modelPath = arg;
        else prompt = arg;
    }
    if (modelPath.empty() || (checkPath.empty() == prompt.empty())) {
        std::fprintf(stderr, "usage: pim-reference <model.pim> --check <reference.json> [--tolerance T] [--ngram <files>]\n"
                             "       pim-reference <model.pim> <prompt> [--tokens N] [--kernels] [--ngram <files>]\n");
        return 2;
    }
    try {
        const ModelFile model(modelPath);
        return checkPath.empty() ? generate(model, prompt, count, kernels) : check(model, checkPath, tolerance);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
