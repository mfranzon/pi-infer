// pim-run <model.pim> <prompt> [--chat] [--tokens N] [--threads N] [--context N]
//
// Greedy generation with the fast engine (src/lfm3_engine.hpp), timing the prompt and the answer
// separately. --chat wraps the prompt as one user turn of LFM3's ChatML; otherwise it is fed as written
// (after <|startoftext|>).

#include "lfm3_engine.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>

using namespace pi;
using Clock = std::chrono::steady_clock;

static double seconds(Clock::time_point since) { return std::chrono::duration<double>(Clock::now() - since).count(); }

int main(int argc, char **argv) {
    std::string modelPath, prompt;
    bool chat = false, havePrompt = false;
    int count = 256;
    Lfm3Engine::Options options;
    try {
        for (int i = 1; i < argc; i++) {
            const std::string arg = argv[i];
            if (arg == "--chat") chat = true;
            else if (arg == "--tokens" && i + 1 < argc) count = std::stoi(argv[++i]);
            else if (arg == "--threads" && i + 1 < argc) options.threads = std::stoi(argv[++i]);
            else if (arg == "--context" && i + 1 < argc) options.maxContext = std::stoi(argv[++i]);
            else if (modelPath.empty()) modelPath = arg;
            else if (!havePrompt) prompt = arg, havePrompt = true;
            else throw std::runtime_error("unexpected argument: " + arg);
        }
        if (modelPath.empty() || !havePrompt) {
            std::fprintf(stderr, "usage: pim-run <model.pim> <prompt> [--chat] [--tokens N] [--threads N] [--context N]\n");
            return 2;
        }
        const ModelFile model(modelPath);
        const Tokenizer tok = Tokenizer::fromJsonText(model.file("tokenizer.json"));
        Lfm3Engine engine(model, options);
        const std::string text = chat ? "<|startoftext|><|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n"
                                      : "<|startoftext|>" + prompt;
        const std::vector<int32_t> ids = tok.encode(text);

        auto start = Clock::now();
        std::span<const float> logits;
        for (size_t i = 0; i < ids.size(); i++) logits = engine.decode(ids[i], i + 1 == ids.size());
        const double promptSeconds = seconds(start);

        start = Clock::now();
        int forwards = 0; // timed: forward passes of generated tokens
        for (int i = 0; i < count; i++) {
            const int32_t next = int32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
            const std::string &bytes = tok.tokenBytes(next);
            std::fwrite(bytes.data(), 1, bytes.size(), stdout);
            std::fflush(stdout);
            if ((tok.isSpecial(next) && bytes == "<|im_end|>") || i + 1 == count) break;
            logits = engine.decode(next);
            forwards++;
        }
        const double answerSeconds = seconds(start);
        std::fprintf(stderr, "\nprompt: %zu tokens, %.2f tok/s; answer: %d tokens, %.2f tok/s (%d threads)\n", ids.size(),
            double(ids.size()) / promptSeconds, forwards + 1, forwards / answerSeconds, options.threads);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
