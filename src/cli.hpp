#pragma once

#include "chat.hpp"
#include "engine.hpp"
#include "model_file.hpp"
#include "net.hpp"
#include "qwen4_engine.hpp"
#include "sampler.hpp"

#include <cstdio>
#include <memory>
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
    Engine::Options engine;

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

// Qwen4 on several nodes (docs/PLAN.md 9.4, 9.5): the same command line on every node apart from --rank. The model
// path may hold %d, the rank: each node has its own file (pim-slice). Rank 0 chats or serves; ranks above it call
// follow() and return when it is done.
struct ClusterFlags {
    static constexpr const char *kUsage = "[--peers host:port,.. --rank K] [--ngram <prefix>] [--placement plans/placement.json] [--spin]";

    std::string peers, ngram, placement = "plans/placement.json";
    int rank = 0;
    bool spin = false;

    bool parse(int argc, char **argv, int &i) {
        const std::string arg = argv[i];
        const bool value = i + 1 < argc;
        if (arg == "--peers" && value) peers = argv[++i];
        else if (arg == "--rank" && value) rank = std::stoi(argv[++i]);
        else if (arg == "--ngram" && value) ngram = argv[++i];
        else if (arg == "--placement" && value) placement = argv[++i];
        else if (arg == "--spin") spin = true;
        else return false;
        return true;
    }
    bool cluster() const { return !peers.empty(); }
    std::string modelPath(std::string path) const {
        const size_t at = path.find("%d");
        if (at != std::string::npos) path.replace(at, 2, std::to_string(rank));
        return path;
    }
};

// An engine for `model` and, in a cluster, its mesh (which must outlive the engine). A Qwen4 model gets the n-gram
// files of its node(s) from --ngram, and 2048 positions of context unless --context says otherwise.
struct EngineSetup {
    std::unique_ptr<Mesh> mesh;
    std::unique_ptr<Engine> engine;
    bool follower() const { return mesh && mesh->rank() > 0; }
    // Ranks above 0: serves rank 0 until it is done.
    void follow() { static_cast<Qwen4Engine &>(*engine).follow(); }
};

inline EngineSetup createEngineSetup(const ModelFile &model, Engine::Options options, const ClusterFlags &cluster) {
    EngineSetup setup;
    const bool qwen4 = model.config()["model_type"].asString() == "qwen4_moe";
    if (!qwen4) {
        if (cluster.cluster() || !cluster.ngram.empty()) throw std::runtime_error("--peers and --ngram are for Qwen4 models");
        setup.engine = createEngine(model, options);
        return setup;
    }
    if (options.maxContext == 0) options.maxContext = 2048;
    std::vector<std::string> endpoints;
    for (size_t at = 0; cluster.cluster();) {
        const size_t comma = std::min(cluster.peers.find(',', at), cluster.peers.size());
        endpoints.push_back(cluster.peers.substr(at, comma - at));
        if (comma == cluster.peers.size()) break;
        at = comma + 1;
    }
    const int nodes = cluster.cluster() ? int(endpoints.size()) : 1;
    std::unique_ptr<Qwen4Engine> engine;
    if (nodes > 1) {
        Mesh::Options mo;
        mo.spin = cluster.spin;
        setup.mesh = std::make_unique<Mesh>(endpoints, cluster.rank, mo);
        Qwen4Cluster c;
        c.mesh = setup.mesh.get();
        c.placement = ExpertPlacement::load(cluster.placement);
        engine = std::make_unique<Qwen4Engine>(model, options, std::move(c));
    } else {
        engine = std::make_unique<Qwen4Engine>(model, options, true);
    }
    if (!cluster.ngram.empty()) {
        std::vector<std::string> files;
        for (int k = cluster.rank * 4 / nodes; k < (cluster.rank + 1) * 4 / nodes; k++) files.push_back(cluster.ngram + "-node" + std::to_string(k) + ".ngram");
        engine->useNGramFiles(files);
    }
    setup.engine = std::move(engine);
    return setup;
}

// The chat options a model's template wants (src/chat.hpp): Qwen4's own format, with its preserve_thinking default.
inline ChatOptions chatOptionsFor(const ModelFile &model) {
    return model.config()["model_type"].asString() == "qwen4_moe" ? qwen4ChatOptions() : ChatOptions{};
}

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
