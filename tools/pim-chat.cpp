// pim-chat <model.pim> [--system TEXT] [--no-think] [--hide-thinking] [--max-tokens N] [generation flags] [cluster flags]
//
// An interactive chat with the fast engine (src/chat_session.hpp): replies stream as they are generated,
// the thinking dimmed (or hidden), and each turn reuses what the engine already processed. Generation flags
// as pim-run's (src/cli.hpp): sampling defaults to the model's generation_config.json.
//
// A line ending in \ continues on the next one. Ctrl-C stops a reply; at the prompt (or Ctrl-D) it quits.
// Commands: /reset (new conversation), /think (thinking on / off), /help, /quit.
//
// Qwen4-35B-A3B on several nodes: the cluster flags of src/cli.hpp (--peers, --rank, --ngram, --placement) on every node with
// the same command line apart from --rank, the model path holding %d for each node's own file (pim-slice). Rank 0 chats; the
// others follow it until it exits.

#include "chat_session.hpp"
#include "cli.hpp"

#include <csignal>
#include <cstdio>
#include <iostream>
#include <string>
#include <unistd.h>

using namespace pi;

namespace {

volatile std::sig_atomic_t generating = 0, interrupted = 0;

void onInterrupt(int) {
    if (!generating) {
        const char nl = '\n';
        (void)!write(STDOUT_FILENO, &nl, 1);
        _exit(0);
    }
    interrupted = 1;
}

const char *kHelp = "/reset  new conversation\n/think  thinking on / off\n/quit   leave (also Ctrl-D)\n"
                    "End a line with \\ to continue it. Ctrl-C stops a reply.\n";

// A line of input, with \ continuations; false at the end of input.
bool readInput(std::string &out, bool color) {
    out.clear();
    for (bool first = true;; first = false) {
        std::fputs(color ? (first ? "\x1b[1m> \x1b[0m" : "\x1b[1m. \x1b[0m") : (first ? "> " : ". "), stdout);
        std::fflush(stdout);
        std::string line;
        if (!std::getline(std::cin, line)) return !out.empty();
        if (!line.empty() && line.back() == '\\') {
            line.pop_back();
            out += line + "\n";
            continue;
        }
        out += line;
        return true;
    }
}

} // namespace

int main(int argc, char **argv) {
    std::string modelPath;
    std::optional<std::string> system;
    bool think = true, showThinking = true;
    int maxTokens = 4096;
    GenerationFlags flags;
    ClusterFlags cluster;
    try {
        for (int i = 1; i < argc; i++) {
            const std::string arg = argv[i];
            if (arg == "--system" && i + 1 < argc) system = argv[++i];
            else if (arg == "--no-think") think = false;
            else if (arg == "--hide-thinking") showThinking = false;
            else if (arg == "--max-tokens" && i + 1 < argc) maxTokens = std::stoi(argv[++i]);
            else if (flags.parse(argc, argv, i) || cluster.parse(argc, argv, i)) continue;
            else if (modelPath.empty()) modelPath = arg;
            else throw std::runtime_error("unexpected argument: " + arg);
        }
        if (modelPath.empty()) {
            std::fprintf(stderr, "usage: pim-chat <model.pim> [--system TEXT] [--no-think] [--hide-thinking] [--max-tokens N] %s %s\n",
                GenerationFlags::kUsage, ClusterFlags::kUsage);
            return 2;
        }
        const ModelFile model(cluster.modelPath(modelPath));
        const Tokenizer tok = Tokenizer::fromJsonText(model.file("tokenizer.json"));
        const std::string_view *chatTemplate = model.findFile("chat_template.jinja");
        if (!chatTemplate || !isKnownChatTemplate(*chatTemplate))
            std::fprintf(stderr, "warning: the model's chat template is not the one src/chat.hpp implements\n");
        const json::Value generation = generationConfig(model);
        const SamplingParams sampling = flags.sampling(generation);
        Sampler sampler(sampling);
        EngineSetup setup = createEngineSetup(model, flags.engine, cluster);
        if (setup.follower()) {
            setup.follow();
            return 0;
        }
        const std::unique_ptr<Engine> &engine = setup.engine;
        ChatSession session(*engine, tok, eosTokens(generation));

        const bool color = isatty(STDOUT_FILENO);
        const char *dim = color ? "\x1b[2m" : "", *plain = color ? "\x1b[0m" : "";
        std::fprintf(stderr, "%s%s; thinking %s. /help for commands.%s\n", dim, describe(sampling).c_str(), think ? "on" : "off", plain);
        std::fflush(stderr);
        std::signal(SIGINT, onInterrupt);

        std::vector<ChatMessage> messages;
        if (system) messages.push_back({"system", *system});
        std::string input;
        while (readInput(input, color)) {
            if (input.empty()) continue;
            if (input == "/quit" || input == "/exit") break;
            if (input == "/help") {
                std::fputs(kHelp, stdout);
                continue;
            }
            if (input == "/reset") {
                messages.resize(system ? 1 : 0);
                session.reset();
                std::fputs("(new conversation)\n", stdout);
                continue;
            }
            if (input == "/think") {
                think = !think;
                std::printf("(thinking %s)\n", think ? "on" : "off");
                continue;
            }
            messages.push_back({"user", input});

            ChatOptions options = chatOptionsFor(model);
            options.enableThinking = think;
            ChatSession::Stats stats;
            bool inThinking = false, shown = false;
            interrupted = 0;
            generating = 1;
            AssistantReply reply;
            try {
                reply = session.reply(messages, options, sampler, maxTokens, [&](std::string_view text, bool thinking) {
                    if (thinking && !showThinking) return !interrupted;
                    if (thinking != inThinking || !shown) {
                        std::fputs(thinking ? dim : plain, stdout);
                        if (!thinking && inThinking) std::fputs("\n\n", stdout);
                        inThinking = thinking, shown = true;
                    }
                    std::fwrite(text.data(), 1, text.size(), stdout);
                    std::fflush(stdout);
                    return !interrupted;
                }, &stats);
            } catch (const std::exception &e) {
                generating = 0;
                messages.pop_back();
                std::fprintf(stderr, "%serror: %s (/reset starts over)\n", plain, e.what());
                continue;
            }
            generating = 0;
            ChatMessage answer("assistant", reply.content, reply.thinking);
            messages.push_back(answer);
            const char *why = stats.finish == ChatSession::Stats::Finish::Cancelled ? ", stopped"
                : stats.finish == ChatSession::Stats::Finish::Length                ? ", cut at the limit"
                                                                                    : "";
            std::printf("%s\n", plain);
            std::fflush(stdout);
            std::fprintf(stderr, "%s[%zu tokens at %.1f tok/s%s; prompt %zu tokens, %zu reused, %.1f s]%s\n", dim,
                stats.generatedTokens, stats.generateSeconds > 0 ? double(stats.generatedTokens) / stats.generateSeconds : 0.0,
                why, stats.promptTokens, stats.reusedTokens, stats.prefillSeconds, plain);
            std::fflush(stderr);
        }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
