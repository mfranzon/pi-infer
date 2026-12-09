// pim-qwen4-bench <model.pim> --ngram <prefix> [--threads N] [--tokens N] [--prompt "text"]
//
// Decodes N tokens greedily with Qwen4Engine (src/qwen4_engine.hpp) after a short prompt, timing each part of
// the token (embedding and residuals, PLE, stream mixers, DeltaNet, attention, router and shared expert, the
// experts, the head), and prints tokens per second and, for the model file's bytes, the floor the memory
// bandwidth sets (--gbps, default 12) for one token: every byte but the embedding's table is read once per
// token, the experts only for the 8 chosen of 256.
#include "model_file.hpp"
#include "qwen4_engine.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

using namespace pi;

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: pim-qwen4-bench <model.pim> --ngram <prefix> [--threads N] [--tokens N] [--prompt text] [--gbps G]\n");
        return 2;
    }
    try {
        std::string prefix, prompt = "The quick brown fox jumps over the lazy dog. In 1969, humans first walked on the Moon, and";
        int threads = 4, tokens = 32;
        double gbps = 12;
        for (int i = 2; i < argc; i++) {
            const std::string a = argv[i];
            if (a == "--ngram" && i + 1 < argc) prefix = argv[++i];
            else if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
            else if (a == "--tokens" && i + 1 < argc) tokens = std::atoi(argv[++i]);
            else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
            else if (a == "--gbps" && i + 1 < argc) gbps = std::atof(argv[++i]);
            else throw std::runtime_error("bad argument " + a);
        }
        const ModelFile model(argv[1]);
        const Tokenizer tok = Tokenizer::fromJsonText(model.file("tokenizer.json"));
        Engine::Options options;
        options.threads = threads;
        options.maxContext = 512;
        Qwen4Engine engine(model, options);
        if (!prefix.empty()) {
            std::vector<std::string> files;
            for (int n = 0; n < 4; n++) files.push_back(prefix + "-node" + std::to_string(n) + ".ngram");
            engine.useNGramFiles(files);
        }
        const std::vector<int32_t> ids = tok.encode(prompt);
        const auto clock = [] { return std::chrono::steady_clock::now(); };
        auto t0 = clock();
        std::span<const float> logits = engine.prefill(ids);
        const double prefillSeconds = std::chrono::duration<double>(clock() - t0).count();
        engine.profiling = true;
        engine.resetProfile();
        t0 = clock();
        for (int i = 0; i < tokens; i++) {
            const int32_t next = int32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
            logits = engine.decode(next);
        }
        const double seconds = std::chrono::duration<double>(clock() - t0).count();
        std::printf("prompt %zu tokens in %.2f s (%.2f tok/s, a token at a time)\n", ids.size(), prefillSeconds,
            double(ids.size()) / prefillSeconds);
        std::printf("decode %d tokens, %d threads: %.2f tok/s, %.1f ms/token\n", tokens, threads, tokens / seconds,
            1e3 * seconds / tokens);
        const Qwen4Engine::Profile &p = engine.profile();
        double sum = 0;
        for (int k = 0; k < Qwen4Engine::kParts; k++) sum += p.seconds[k];
        for (int k = 0; k < Qwen4Engine::kParts; k++)
            std::printf("  %-26s %7.2f ms/token  %4.1f%%\n", Qwen4Engine::partName(k), 1e3 * p.seconds[k] / double(p.tokens),
                100 * p.seconds[k] / sum);

        // the floor: bytes read for one token
        const Qwen4Config &c = engine.config();
        size_t total = 0, embed = 0, experts = 0;
        for (const TensorInfo &t : model.tensors()) {
            total += t.nbytes;
            if (t.name.find("embed_tokens") != std::string::npos) embed += t.nbytes;
            if (t.name.find(".mlp.experts.") != std::string::npos) experts += t.nbytes;
        }
        const double perToken = double(total - embed - experts) + double(experts) * c.expertsPerToken / c.numExperts;
        std::printf("model file %.2f GB; read per token %.1f MB (experts %d of %d: %.1f MB) -> floor %.1f ms at %.0f GB/s\n",
            double(total) / 1e9, perToken / 1e6, c.expertsPerToken, c.numExperts,
            double(experts) * c.expertsPerToken / c.numExperts / 1e6, 1e3 * perToken / (gbps * 1e9), gbps);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
