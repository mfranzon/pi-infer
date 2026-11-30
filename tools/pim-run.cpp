// pim-run <model.pim> <prompt> [--chat [--system TEXT] [--no-think]] [--tokens N | --steps N] [--threads N] [--prefill-threads N] [--batch N]
//         [--context N] [--greedy] [--temperature T] [--top-k K] [--top-p P] [--repetition-penalty R] [--seed S]
//
// Generation with the fast engine (src/lfm3_engine.hpp), timing the prompt (prefilled in batches; --batch 1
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
#include "lfm3_engine.hpp"
#include "sampler.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <optional>
#include <random>
#include <string>

using namespace pi;
using Clock = std::chrono::steady_clock;

static double seconds(Clock::time_point since) { return std::chrono::duration<double>(Clock::now() - since).count(); }

int main(int argc, char **argv) {
    std::string modelPath, prompt;
    bool chat = false, havePrompt = false, think = true;
    std::optional<std::string> system;
    int count = 256, steps = 0;
    Lfm3Engine::Options options;
    bool greedy = false;
    std::optional<float> temperature, topP, penalty;
    std::optional<int> topK;
    std::optional<uint64_t> seed;
    try {
        for (int i = 1; i < argc; i++) {
            const std::string arg = argv[i];
            if (arg == "--chat") chat = true;
            else if (arg == "--system" && i + 1 < argc) system = argv[++i];
            else if (arg == "--no-think") think = false;
            else if (arg == "--tokens" && i + 1 < argc) count = std::stoi(argv[++i]);
            else if (arg == "--steps" && i + 1 < argc) steps = std::stoi(argv[++i]);
            else if (arg == "--threads" && i + 1 < argc) options.threads = std::stoi(argv[++i]);
            else if (arg == "--prefill-threads" && i + 1 < argc) options.prefillThreads = std::stoi(argv[++i]);
            else if (arg == "--batch" && i + 1 < argc) options.batch = std::stoi(argv[++i]);
            else if (arg == "--context" && i + 1 < argc) options.maxContext = std::stoi(argv[++i]);
            else if (arg == "--greedy") greedy = true;
            else if (arg == "--temperature" && i + 1 < argc) temperature = std::stof(argv[++i]);
            else if (arg == "--top-k" && i + 1 < argc) topK = std::stoi(argv[++i]);
            else if (arg == "--top-p" && i + 1 < argc) topP = std::stof(argv[++i]);
            else if (arg == "--repetition-penalty" && i + 1 < argc) penalty = std::stof(argv[++i]);
            else if (arg == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
            else if (modelPath.empty()) modelPath = arg;
            else if (!havePrompt) prompt = arg, havePrompt = true;
            else throw std::runtime_error("unexpected argument: " + arg);
        }
        if (modelPath.empty() || !havePrompt) {
            std::fprintf(stderr, "usage: pim-run <model.pim> <prompt> [--chat [--system TEXT] [--no-think]] "
                                 "[--tokens N | --steps N] [--threads N] "
                                 "[--prefill-threads N] [--batch N] [--context N] [--greedy] [--temperature T] "
                                 "[--top-k K] [--top-p P] [--repetition-penalty R] [--seed S]\n");
            return 2;
        }
        const ModelFile model(modelPath);
        const Tokenizer tok = Tokenizer::fromJsonText(model.file("tokenizer.json"));
        const std::string_view *generationFile = model.findFile("generation_config.json");
        const json::Value generation = generationFile ? json::parse(*generationFile) : json::Value::object({});
        SamplingParams sampling = SamplingParams::fromGenerationConfig(generation);
        if (temperature) sampling.temperature = *temperature;
        if (topK) sampling.topK = *topK;
        if (topP) sampling.topP = *topP;
        if (penalty) sampling.repetitionPenalty = *penalty;
        if (greedy) sampling.temperature = 0, sampling.repetitionPenalty = 1;
        sampling.seed = seed ? *seed : std::random_device{}() * 0x100000001ull + std::random_device{}();
        Sampler sampler(sampling);
        const std::vector<int32_t> eos = eosTokens(generation);
        Lfm3Engine engine(model, options);
        std::string text = "<|startoftext|>" + prompt;
        if (chat) {
            const std::string_view *chatTemplate = model.findFile("chat_template.jinja");
            if (!chatTemplate || !isKnownChatTemplate(*chatTemplate))
                std::fprintf(stderr, "warning: the model's chat template is not the one src/chat.hpp implements\n");
            std::vector<ChatMessage> messages;
            if (system) messages.push_back({"system", *system, std::nullopt, true});
            messages.push_back({"user", prompt, std::nullopt, true});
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
        std::span<const float> logits = engine.prefill(ids);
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
            logits = engine.decode(next);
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
        if (sampling.temperature == 0) std::fprintf(stderr, "greedy\n");
        else
            std::fprintf(stderr, "temperature %g, top-k %d, top-p %g, repetition penalty %g, seed %llu\n",
                double(sampling.temperature), sampling.topK, double(sampling.topP), double(sampling.repetitionPenalty),
                (unsigned long long)sampling.seed);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
