// pim-quality <reference.pim> <candidate.pim>... [--text <file>]... [--chat <file>]... [--generate N]
//
// A model written kernels:<file.pim> runs its quantized products through the decode kernels (int8
// activations) instead of dequantized f32 weights; engine:<file.pim> runs the fast engine
// (src/lfm3_engine.hpp) instead of the reference.
// How much a model file's weight format changes the model's predictions: the reference forward pass
// (src/lfm3.hpp) runs the reference and every candidate in lockstep over the same tokens, and compares
// their next-token distributions at every position:
//   KL      mean (and worst) KL(reference || candidate), in nats
//   top-1   how often the candidates' argmax is the reference's
//   ppl     perplexity of the text's own next tokens (--text only)
// --text scores a file's raw text. --chat makes a file the user turn of a chat; the reference then answers
// it greedily for N tokens (default 128) and the candidates are fed the same answer, so the comparison
// covers text the model itself produces.

#include "lfm3.hpp"
#include "lfm3_engine.hpp"
#include "mapped_file.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>

using namespace pi;

namespace {

std::vector<double> logSoftmax(const std::vector<float> &logits) {
    const double m = *std::max_element(logits.begin(), logits.end());
    double s = 0;
    for (float x : logits) s += std::exp(double(x) - m);
    const double lse = m + std::log(s);
    std::vector<double> out(logits.size());
    for (size_t i = 0; i < logits.size(); i++) out[i] = double(logits[i]) - lse;
    return out;
}

size_t argmax(const std::vector<float> &v) { return size_t(std::max_element(v.begin(), v.end()) - v.begin()); }

struct Stats {
    double klSum = 0, klMax = 0, nllSum = 0;
    size_t positions = 0, agree = 0, scored = 0;
};

struct Model {
    std::string path;
    std::unique_ptr<ModelFile> file;
    std::unique_ptr<Lfm3Reference> reference;
    std::unique_ptr<Lfm3Engine> engine;

    void reset() { reference ? reference->reset() : engine->reset(); }
    std::vector<float> forward(int32_t token) {
        if (reference) return reference->forward(token);
        const std::span<const float> logits = engine->decode(token);
        return {logits.begin(), logits.end()};
    }
};

void printRow(const std::string &name, const Stats &s, bool withPpl) {
    std::printf("  %-36s  %9.5f  %8.4f  %6.2f%%", name.c_str(), s.positions ? s.klSum / double(s.positions) : 0.0, s.klMax,
        s.positions ? 100.0 * double(s.agree) / double(s.positions) : 0.0);
    if (withPpl && s.scored) std::printf("  %8.3f", std::exp(s.nllSum / double(s.scored)));
    std::printf("\n");
}

// Feeds `tokens` (then, if generate > 0, the reference's greedy answer) to every model; returns stats per
// model (index 0: the reference against itself, for its perplexity).
std::vector<Stats> run(std::vector<Model> &models, std::vector<int32_t> tokens, size_t generate, bool scoreText) {
    std::vector<Stats> stats(models.size());
    for (Model &m : models) m.reset();
    const size_t promptLength = tokens.size();
    for (size_t i = 0; i < tokens.size(); i++) {
        std::vector<std::vector<double>> logp;
        size_t refTop = 0;
        for (size_t k = 0; k < models.size(); k++) {
            const std::vector<float> logits = models[k].forward(tokens[i]);
            const size_t top = argmax(logits);
            if (k == 0) refTop = top;
            logp.push_back(logSoftmax(logits));
            Stats &s = stats[k];
            if (k > 0) {
                double kl = 0;
                for (size_t v = 0; v < logp[0].size(); v++) kl += std::exp(logp[0][v]) * (logp[0][v] - logp[k][v]);
                s.klSum += kl;
                s.klMax = std::max(s.klMax, kl);
            }
            s.agree += top == refTop;
            s.positions++;
            if (scoreText && i + 1 < tokens.size()) s.nllSum -= logp[k][tokens[i + 1]], s.scored++;
        }
        if (i + 1 == tokens.size() && tokens.size() < promptLength + generate) tokens.push_back(int32_t(refTop));
        std::fprintf(stderr, "\r%zu/%zu", i + 1, promptLength + generate);
    }
    std::fprintf(stderr, "\r");
    return stats;
}

} // namespace

int main(int argc, char **argv) {
    std::vector<std::string> paths, texts, chats;
    size_t generate = 128;
    for (int i = 1; i < argc; i++) {
        const std::string arg = argv[i];
        if (arg == "--text" && i + 1 < argc) texts.push_back(argv[++i]);
        else if (arg == "--chat" && i + 1 < argc) chats.push_back(argv[++i]);
        else if (arg == "--generate" && i + 1 < argc) generate = std::stoul(argv[++i]);
        else paths.push_back(arg);
    }
    if (paths.size() < 2 || texts.size() + chats.size() == 0) {
        std::fprintf(stderr, "usage: pim-quality <reference.pim> <candidate.pim>... [--text <file>]... [--chat <file>]... "
                             "[--generate N]\n");
        return 2;
    }
    try {
        std::vector<Model> models;
        for (const std::string &p : paths) {
            const bool kernels = p.rfind("kernels:", 0) == 0, engine = p.rfind("engine:", 0) == 0;
            Model m{p, std::make_unique<ModelFile>(kernels ? p.substr(8) : engine ? p.substr(7) : p), nullptr, nullptr};
            if (engine) {
                m.engine = std::make_unique<Lfm3Engine>(*m.file, Lfm3Engine::Options{4096, 3});
            } else {
                m.reference = std::make_unique<Lfm3Reference>(*m.file);
                m.reference->useKernels = kernels;
            }
            models.push_back(std::move(m));
        }
        const Tokenizer tok = Tokenizer::fromJsonText(models[0].file->file("tokenizer.json"));

        const auto report = [&](const std::string &title, const std::vector<Stats> &stats, bool withPpl) {
            std::printf("%s\n  %-36s  %9s  %8s  %7s%s\n", title.c_str(), "model", "mean KL", "max KL", "top-1",
                withPpl ? "       ppl" : "");
            for (size_t k = 0; k < models.size(); k++) printRow(models[k].path, stats[k], withPpl);
            std::fflush(stdout);
        };
        for (const std::string &path : texts) {
            const std::vector<int32_t> ids = tok.encode("<|startoftext|>" + readTextFile(path));
            report("text " + path + " (" + std::to_string(ids.size()) + " tokens)", run(models, ids, 0, true), true);
        }
        for (const std::string &path : chats) {
            const std::vector<int32_t> ids = tok.encode("<|startoftext|><|im_start|>user\n" + readTextFile(path) +
                "<|im_end|>\n<|im_start|>assistant\n");
            report("chat " + path + " (" + std::to_string(ids.size()) + " prompt tokens, " + std::to_string(generate) +
                    " answer tokens from the reference)",
                run(models, ids, generate, false), false);
        }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
