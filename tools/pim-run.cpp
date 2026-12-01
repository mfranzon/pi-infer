// pim-run <model.pim> <prompt> [--chat [--system TEXT] [--no-think]] [--tokens N | --steps N]
//         [--greedy] [--temperature T] [--top-k K] [--top-p P] [--repetition-penalty R] [--seed S]
//         [--threads N] [--prefill-threads N] [--batch N] [--context N]       (src/cli.hpp, as pim-chat)
//
// Generation with the fast engine (src/engine.hpp), timing the prompt (prefilled in batches; --batch 1
// feeds it a token at a time) and the answer separately. --chat makes the prompt a user turn of LFM3's chat
// format (src/chat.hpp; --system adds a system turn, --no-think turns thinking off); otherwise it is fed as
// written (after <|startoftext|>). It stops at the model's eos_token_id.
//
// Sampling (src/sampler.hpp) defaults to the model's generation_config.json; the flags override it, --greedy
// takes the argmax. Without --seed the seed is random; it is printed, so a run can be repeated.
//
// --steps N runs like dllama's `inference --steps N` (tools/bench.sh): N positions in all, prompt included,
// without stopping at the end of a turn, and ends with dllama's Evaluation / Prediction summary.

#include "chat.hpp"
#include "cli.hpp"
#include "engine.hpp"
#include "sampler.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <optional>
#include <string>

using namespace pi;
using Clock = std::chrono::steady_clock;

static double seconds(Clock::time_point since) { return std::chrono::duration<double>(Clock::now() - since).count(); }

int main(int argc, char **argv) {
    std::string modelPath, prompt;
    bool chat = false, havePrompt = false, think = true;
    std::optional<std::string> system;
    int count = 256, steps = 0;
    GenerationFlags flags;
    try {
        for (int i = 1; i < argc; i++) {
            const std::string arg = argv[i];
            if (arg == "--chat") chat = true;
            else if (arg == "--system" && i + 1 < argc) system = argv[++i];
            else if (arg == "--no-think") think = false;
            else if (arg == "--tokens" && i + 1 < argc) count = std::stoi(argv[++i]);
            else if (arg == "--steps" && i + 1 < argc) steps = std::stoi(argv[++i]);
            else if (flags.parse(argc, argv, i)) continue;
            else if (modelPath.empty()) modelPath = arg;
            else if (!havePrompt) prompt = arg, havePrompt = true;
            else throw std::runtime_error("unexpected argument: " + arg);
        }
        if (modelPath.empty() || !havePrompt) {
            std::fprintf(stderr, "usage: pim-run <model.pim> <prompt> [--chat [--system TEXT] [--no-think]] "
                                 "[--tokens N | --steps N] %s\n", GenerationFlags::kUsage);
            return 2;
        }
        const ModelFile model(modelPath);
        const Tokenizer tok = Tokenizer::fromJsonText(model.file("tokenizer.json"));
        const json::Value generation = generationConfig(model);
        const SamplingParams sampling = flags.sampling(generation);
        Sampler sampler(sampling);
        const std::vector<int32_t> eos = eosTokens(generation);
        const std::unique_ptr<Engine> engine = createEngine(model, flags.engine);
        const Engine::Options &options = engine->options();
        // LFM3 starts every sequence with <|startoftext|>; Qwen3 has no start token.
        std::string text = (tok.addedTokenId("<|startoftext|>") >= 0 ? "<|startoftext|>" : "") + prompt;
        // the logits past the tokenizer's ids (the embedding's padding rows) are never sampled
        const size_t vocab = std::min(size_t(engine->vocabSize()), tok.vocabSize());
        if (chat) {
            const std::string_view *chatTemplate = model.findFile("chat_template.jinja");
            if (!chatTemplate || !isKnownChatTemplate(*chatTemplate))
                std::fprintf(stderr, "warning: the model's chat template is not the one src/chat.hpp implements\n");
            std::vector<ChatMessage> messages;
            if (system) messages.push_back({"system", *system});
            messages.push_back({"user", prompt});
            ChatOptions chatOptions;
            chatOptions.enableThinking = think;
            text = renderChat(messages, chatOptions);
        }
        std::vector<int32_t> ids = tok.encode(text);
        const size_t promptTokens = ids.size();
        if (steps > 0) {
            if (size_t(steps) <= promptTokens) throw std::runtime_error("--steps must exceed the prompt's tokens");
            count = steps - int(promptTokens);
        }

        auto start = Clock::now();
        std::span<const float> logits = engine->prefill(ids).first(vocab);
        const double promptSeconds = seconds(start);

        start = Clock::now();
        int forwards = 0; // timed: forward passes of generated tokens
        for (int i = 0; i < count; i++) {
            const int32_t next = sampler.sample(logits, ids);
            ids.push_back(next);
            const bool end = std::find(eos.begin(), eos.end(), next) != eos.end();
            if (!end || steps > 0) {
                const std::string &bytes = tok.tokenBytes(next);
                std::fwrite(bytes.data(), 1, bytes.size(), stdout);
                std::fflush(stdout);
            }
            if ((steps == 0 && end) || i + 1 == count) break;
            logits = engine->decode(next).first(vocab);
            forwards++;
        }
        const double answerSeconds = seconds(start);
        if (steps > 0) {
            // dllama's summary: Prediction counts every generated token, the forward passes timed
            std::printf("\n\nEvaluation\n    nTokens: %zu\n   tokens/s: %.2f (%.2f ms/tok)\n", promptTokens,
                double(promptTokens) / promptSeconds, promptSeconds * 1e3 / double(promptTokens));
            std::printf("Prediction\n    nTokens: %d\n   tokens/s: %.2f (%.2f ms/tok)\n", count, forwards / answerSeconds,
                answerSeconds * 1e3 / forwards);
            return 0;
        }
        std::fprintf(stderr, "\nprompt: %zu tokens, %.2f tok/s (batches of %d, %d threads); answer: %d tokens, %.2f tok/s (%d threads)\n",
            promptTokens, double(promptTokens) / promptSeconds, options.batch, options.prefillThreads, forwards + 1,
            forwards / answerSeconds, options.threads);
        std::fprintf(stderr, "%s; context %d\n", describe(sampling).c_str(), options.maxContext);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
