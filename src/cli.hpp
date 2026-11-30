#pragma once

#include "lfm3_engine.hpp"
#include "model_file.hpp"
#include "sampler.hpp"

#include <cstdio>
#include <optional>
#include <random>
#include <string>

// Command-line flags shared by the tools that generate text (pim-run, pim-chat).
namespace pi {

struct GenerationFlags {
    static constexpr const char *kUsage =
        "[--greedy] [--temperature T] [--top-k K] [--top-p P] [--repetition-penalty R] [--seed S] "
        "[--threads N] [--prefill-threads N] [--batch N] [--context N]";

    bool greedy = false;
    std::optional<float> temperature, topP, repetitionPenalty;
    std::optional<int> topK;
    std::optional<uint64_t> seed;
    Lfm3Engine::Options engine;

    // If argv[i] is one of these flags, takes it (and its value, advancing i) and returns true.
    bool parse(int argc, char **argv, int &i) {
        const std::string arg = argv[i];
        const bool value = i + 1 < argc;
        if (arg == "--greedy") greedy = true;
        else if (arg == "--temperature" && value) temperature = std::stof(argv[++i]);
        else if (arg == "--top-k" && value) topK = std::stoi(argv[++i]);
        else if (arg == "--top-p" && value) topP = std::stof(argv[++i]);
        else if (arg == "--repetition-penalty" && value) repetitionPenalty = std::stof(argv[++i]);
        else if (arg == "--seed" && value) seed = std::stoull(argv[++i]);
        else if (arg == "--threads" && value) engine.threads = std::stoi(argv[++i]);
        else if (arg == "--prefill-threads" && value) engine.prefillThreads = std::stoi(argv[++i]);
        else if (arg == "--batch" && value) engine.batch = std::stoi(argv[++i]);
        else if (arg == "--context" && value) engine.maxContext = std::stoi(argv[++i]);
        else return false;
        return true;
    }

    // The model's generation_config.json with the flags on top; a random seed unless one was given.
    SamplingParams sampling(const json::Value &generationConfig) const {
        SamplingParams p = SamplingParams::fromGenerationConfig(generationConfig);
        if (temperature) p.temperature = *temperature;
        if (topK) p.topK = *topK;
        if (topP) p.topP = *topP;
        if (repetitionPenalty) p.repetitionPenalty = *repetitionPenalty;
        if (greedy) p.temperature = 0, p.repetitionPenalty = 1;
        p.seed = seed ? *seed : std::random_device{}() * 0x100000001ull + std::random_device{}();
        return p;
    }
};

// "greedy", or the settings and seed (to repeat a run).
inline std::string describe(const SamplingParams &p) {
    char line[200];
    if (p.temperature == 0) {
        if (p.repetitionPenalty == 1) return "greedy";
        std::snprintf(line, sizeof line, "greedy, repetition penalty %g", double(p.repetitionPenalty));
        return line;
    }
    std::snprintf(line, sizeof line, "temperature %g, top-k %d, top-p %g, repetition penalty %g, seed %llu",
        double(p.temperature), p.topK, double(p.topP), double(p.repetitionPenalty), (unsigned long long)p.seed);
    return line;
}

// The model's generation_config.json, or {} if it has none.
inline json::Value generationConfig(const ModelFile &model) {
    const std::string_view *file = model.findFile("generation_config.json");
    return file ? json::parse(*file) : json::Value::object({});
}

} // namespace pi
