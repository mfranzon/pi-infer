// pim-quality <reference.pim> <candidate.pim>... [--text <file>]... [--chat <file>]... [--generate N]
//
// A model written kernels:<file.pim> runs its quantized products through the decode kernels (int8
// activations) instead of dequantized f32 weights; engine:<file.pim> runs the fast engine
// (src/engine.hpp) instead of the reference, a token at a time; prefill:<file.pim> runs the engine in
// batches (Engine::evaluate) wherever the next tokens are already known: all of a text, and the prompt
// of a chat (the answer is generated a token at a time, so it is fed that way, after the batched prompt).
// How much a model file's weight format changes the model's predictions: the reference forward pass
// (src/model.hpp) runs the reference and every candidate in lockstep over the same tokens, and compares
// their next-token distributions at every position:
//   KL      mean (and worst) KL(reference || candidate), in nats
//   top-1   how often the candidates' argmax is the reference's
//   ppl     perplexity of the text's own next tokens (--text only)
// --text scores a file's raw text. --chat makes a file the user turn of a chat; the reference then answers
// it greedily for N tokens (default 128) and the candidates are fed the same answer, so the comparison
// covers text the model itself produces.
//
// <model>#experts=@<plan file> gives every expert its own dtypes (src/expert_plan.hpp).
//
// --ref-cache <dir> keeps the reference's logits for each --text (dir/<file name>.ref, 1 MB a token for
// Qwen4): the first run writes them, later runs over the same text read them and do not run the reference at
// all, which halves a full-model candidate's time. Delete the files when the reference model, its table or the
// text change.
//
// A Qwen4 model written <model>#experts=<dtype>[,<down dtype>] computes its routed experts at that low-bit
// format (q2, q2k, q3k, q4, q8), quantized from the checkpoint's weights as they are first used, so a
// bf16 checkpoint measures the experts' format alone; the second dtype is for the down projections (default:
// the same). The quantized experts stay in memory (q2k: 9.6 GB of the full model), so run big models one
// candidate at a time. Fragments combine: <model>#ngram=<prefix>#experts=q2k.
//
// A Qwen4 model written <model>#ngram=<prefix> reads its n-gram table from <prefix>-node0.ngram, -node1, ...
// (pim-convert --ngram), so the table's formats compare like the weights'.

#include "engine.hpp"
#include "mapped_file.hpp"
#include "model.hpp"
#include "qwen4.hpp"
#include "qwen4_engine.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <optional>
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
    std::unique_ptr<ReferenceModel> reference;
    std::unique_ptr<Engine> engine;
    bool batched = false;
    std::vector<float> pending; // batched: logits of positions [next, next + pending / vocab)
    size_t next = 0;
    std::FILE *cache = nullptr; // --ref-cache: the reference's logits of the text, read back (replay) or being written
    bool replay = false;
    size_t cachedVocab = 0;

    void reset() {
        if (reference) reference->reset();
        else if (engine) engine->reset();
        pending.clear(), next = 0;
    }
    void openCache(const std::string &path) {
        if (cache) std::fclose(cache);
        cache = nullptr;
        if (path.empty()) return;
        replay = std::filesystem::exists(path);
        cache = std::fopen(path.c_str(), replay ? "rb" : "wb");
        if (!cache) throw std::runtime_error("cannot open " + path);
        uint32_t vocab = uint32_t(reference ? reference->vocabSize() : 0);
        if (replay) {
            if (std::fread(&vocab, 4, 1, cache) != 1) throw std::runtime_error(path + ": empty");
        } else std::fwrite(&vocab, 4, 1, cache);
        cachedVocab = vocab;
    }
    // The logits after tokens[i]; called for i = 0, 1, 2... with tokens[0..i] known.
    std::vector<float> forward(const std::vector<int32_t> &tokens, size_t i) {
        if (replay && cache) {
            std::vector<float> logits(cachedVocab);
            if (std::fread(logits.data(), 4, logits.size(), cache) != logits.size()) throw std::runtime_error("reference cache too short");
            return logits;
        }
        if (reference && cache) {
            std::vector<float> logits = reference->forward(tokens[i]);
            std::fwrite(logits.data(), 4, logits.size(), cache);
            return logits;
        }
        if (reference) return reference->forward(tokens[i]);
        if (!batched) {
            const std::span<const float> logits = engine->decode(tokens[i]);
            return {logits.begin(), logits.end()};
        }
        const size_t vocab = size_t(engine->vocabSize());
        if (pending.empty()) {
            const size_t n = std::min(tokens.size() - i, size_t(engine->options().batch));
            const std::span<const float> logits = engine->evaluate(std::span(tokens).subspan(i, n));
            pending.assign(logits.begin(), logits.end());
            next = i;
        }
        std::vector<float> out(pending.begin() + (i - next) * vocab, pending.begin() + (i - next + 1) * vocab);
        if ((i - next + 1) * vocab == pending.size()) pending.clear();
        return out;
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
std::vector<Stats> run(std::vector<Model> &models, std::vector<int32_t> tokens, size_t generate, bool scoreText,
    const std::string &cachePath = "") {
    std::vector<Stats> stats(models.size());
    for (Model &m : models) m.reset();
    models[0].openCache(cachePath);
    const size_t promptLength = tokens.size();
    for (size_t i = 0; i < tokens.size(); i++) {
        std::vector<std::vector<double>> logp;
        size_t refTop = 0;
        for (size_t k = 0; k < models.size(); k++) {
            const std::vector<float> logits = models[k].forward(tokens, i);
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
    std::string refCache;
    for (int i = 1; i < argc; i++) {
        const std::string arg = argv[i];
        if (arg == "--text" && i + 1 < argc) texts.push_back(argv[++i]);
        else if (arg == "--chat" && i + 1 < argc) chats.push_back(argv[++i]);
        else if (arg == "--ref-cache" && i + 1 < argc) refCache = argv[++i];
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
            const bool batched = p.rfind("prefill:", 0) == 0;
            const size_t prefix = kernels ? 8 : engine ? 7 : batched ? 8 : 0;
            const size_t hash = p.find('#');
            std::vector<std::string> ngramFiles;
            std::optional<std::pair<DType, DType>> experts;
            std::string expertPlan;
            for (size_t at = hash; at != std::string::npos;) {
                const size_t next = p.find('#', at + 1);
                const std::string fragment = p.substr(at + 1, next == std::string::npos ? next : next - at - 1);
                at = next;
                if (fragment.rfind("experts=", 0) == 0) {
                    const std::string spec = fragment.substr(8);
                    if (!spec.empty() && spec[0] == '@') {
                        expertPlan = spec.substr(1);
                        continue;
                    }
                    const size_t comma = spec.find(',');
                    const DType gateUp = parseDType(spec.substr(0, comma));
                    experts = {gateUp, comma == std::string::npos ? gateUp : parseDType(spec.substr(comma + 1))};
                    continue;
                }
                if (fragment.rfind("ngram=", 0) != 0) throw std::runtime_error(p + ": unknown fragment #" + fragment);
                const std::string ngram = fragment.substr(6);
                for (int k = 0; std::filesystem::exists(ngram + "-node" + std::to_string(k) + ".ngram"); k++)
                    ngramFiles.push_back(ngram + "-node" + std::to_string(k) + ".ngram");
                if (ngramFiles.empty()) throw std::runtime_error("no " + ngram + "-node0.ngram");
            }
            Model m;
            m.path = p, m.file = std::make_unique<ModelFile>(p.substr(prefix, hash - prefix)), m.batched = batched;
            // with --ref-cache, a reference whose logits are all cached is not run (nor loaded)
            const bool cached = !refCache.empty() && paths.size() > 1 && p == paths[0] && chats.empty() &&
                std::all_of(texts.begin(), texts.end(), [&](const std::string &t) {
                    return std::filesystem::exists(refCache + "/" + std::filesystem::path(t).filename().string() + ".ref");
                });
            if (cached) {
            } else if (engine || batched) {
                Engine::Options options;
                options.maxContext = 4096;
                m.engine = createEngine(*m.file, options);
            } else {
                m.reference = createReference(*m.file);
                m.reference->useKernels = kernels;
            }
            if (cached) {
                // the reference is replayed from its cache: nothing to configure
            } else if (!expertPlan.empty()) {
                auto *qwen4 = dynamic_cast<Qwen4Reference *>(m.reference.get());
                if (!qwen4) throw std::runtime_error(p + ": #experts= is for the Qwen4 reference");
                qwen4->quantizeExperts(ExpertPlan::load(expertPlan, qwen4->config().numLayers, qwen4->config().numExperts));
            }
            if (!cached && experts) {
                auto *qwen4 = dynamic_cast<Qwen4Reference *>(m.reference.get());
                if (!qwen4) throw std::runtime_error(p + ": #experts= is for the Qwen4 reference");
                qwen4->quantizeExperts(experts->first, experts->second);
            }
            if (!cached && !ngramFiles.empty()) {
                if (auto *engine4 = dynamic_cast<Qwen4Engine *>(m.engine.get())) {
                    engine4->useNGramFiles(ngramFiles);
                } else {
                    auto *qwen4 = dynamic_cast<Qwen4Reference *>(m.reference.get());
                    if (!qwen4) throw std::runtime_error(p + ": #ngram= is for the Qwen4 models");
                    qwen4->useNGramFiles(ngramFiles);
                }
            }
            models.push_back(std::move(m));
        }
        const Tokenizer tok = Tokenizer::fromJsonText(models[0].file->file("tokenizer.json"));
        if (!refCache.empty()) std::filesystem::create_directories(refCache);
        // LFM3 starts every sequence with <|startoftext|>; Qwen3's chat template adds no start token.
        const std::string start = tok.addedTokenId("<|startoftext|>") >= 0 ? "<|startoftext|>" : "";

        const auto report = [&](const std::string &title, const std::vector<Stats> &stats, bool withPpl) {
            std::printf("%s\n  %-36s  %9s  %8s  %7s%s\n", title.c_str(), "model", "mean KL", "max KL", "top-1",
                withPpl ? "       ppl" : "");
            for (size_t k = 0; k < models.size(); k++) printRow(models[k].path, stats[k], withPpl);
            std::fflush(stdout);
        };
        for (const std::string &path : texts) {
            const std::vector<int32_t> ids = tok.encode(start + readTextFile(path));
            const std::string cacheFile = refCache.empty() ? "" : refCache + "/" + std::filesystem::path(path).filename().string() + ".ref";
            report("text " + path + " (" + std::to_string(ids.size()) + " tokens)", run(models, ids, 0, true, cacheFile), true);
        }
        for (const std::string &path : chats) {
            const std::vector<int32_t> ids = tok.encode(start + "<|im_start|>user\n" + readTextFile(path) +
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
