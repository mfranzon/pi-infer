// pim-route <model> <out.route> [--ngram <prefix>] <text file>... [--max-tokens N]
//
// Runs the Qwen4 f32 reference over each text file (a separate sequence each, cut to N tokens, default 512)
// and writes which experts the router chose, for every position and layer (docs/PLAN.md step 9.2b):
//   "PIMR" u32 layers u32 k u32 experts u32 segments
//   per segment: u32 nameLength, name, u32 tokens, then [tokens][layers][k] u16 expert ids and
//   [tokens][layers][k] f32 weights (the renormalised top-k weights the model uses)
// tools/route-analysis.py reads it.

#include "mapped_file.hpp"
#include "model.hpp"
#include "qwen4.hpp"
#include "strings.hpp"
#include "tokenizer.hpp"

#include <cstdio>
#include <filesystem>

using namespace pi;

template <typename T> static void put(std::FILE *f, T v) { std::fwrite(&v, sizeof v, 1, f); }

int main(int argc, char **argv) {
    std::string modelPath, outPath, ngram;
    std::vector<std::string> texts;
    size_t maxTokens = 512;
    for (int i = 1; i < argc; i++) {
        const std::string arg = argv[i];
        if (arg == "--ngram" && i + 1 < argc) ngram = argv[++i];
        else if (arg == "--max-tokens" && i + 1 < argc) maxTokens = std::stoul(argv[++i]);
        else if (modelPath.empty()) modelPath = arg;
        else if (outPath.empty()) outPath = arg;
        else texts.push_back(arg);
    }
    if (texts.empty()) {
        std::fprintf(stderr, "usage: pim-route <model> <out.route> [--ngram <prefix>] [--max-tokens N] <text file>...\n");
        return 2;
    }
    try {
        const ModelFile file(modelPath);
        auto reference = createReference(file);
        auto *qwen4 = dynamic_cast<Qwen4Reference *>(reference.get());
        if (!qwen4) throw std::runtime_error("not a Qwen4 model");
        if (!ngram.empty()) {
            std::vector<std::string> files;
            for (int k = 0; std::filesystem::exists(ngram + "-node" + std::to_string(k) + ".ngram"); k++)
                files.push_back(ngram + "-node" + std::to_string(k) + ".ngram");
            qwen4->useNGramFiles(files);
        }
        const Qwen4Config &c = qwen4->config();
        const Tokenizer tok = Tokenizer::fromJsonText(file.file("tokenizer.json"));
        std::FILE *out = std::fopen(outPath.c_str(), "wb");
        if (!out) throw std::runtime_error("cannot write " + outPath);
        std::fwrite("PIMR", 1, 4, out);
        for (uint32_t v : {uint32_t(c.numLayers), uint32_t(c.expertsPerToken), uint32_t(c.numExperts), uint32_t(texts.size())}) put(out, v);
        std::vector<uint16_t> ids;
        std::vector<float> weights;
        qwen4->onRoute = [&](int, std::span<const int> e, std::span<const float> w) {
            for (int v : e) ids.push_back(uint16_t(v));
            weights.insert(weights.end(), w.begin(), w.end());
        };
        for (const std::string &path : texts) {
            std::vector<int32_t> tokens = tok.encode(readTextFile(path));
            if (tokens.size() > maxTokens) tokens.resize(maxTokens);
            qwen4->reset();
            ids.clear(), weights.clear();
            for (size_t i = 0; i < tokens.size(); i++) {
                qwen4->forward(tokens[i], false);
                std::fprintf(stderr, "\r%s %zu/%zu", path.c_str(), i + 1, tokens.size());
            }
            std::fprintf(stderr, "\n");
            put(out, uint32_t(path.size()));
            std::fwrite(path.data(), 1, path.size(), out);
            put(out, uint32_t(tokens.size()));
            std::fwrite(ids.data(), sizeof(uint16_t), ids.size(), out);
            std::fwrite(weights.data(), sizeof(float), weights.size(), out);
            std::fflush(out);
        }
        std::fclose(out);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
