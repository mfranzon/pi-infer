// pim-serve <model.pim> [--host ADDRESS] [--port N] [--api-key KEY] [--think-inline] [generation flags] [cluster flags]
//
// An OpenAI-compatible chat API over the fast engine (src/openai_api.hpp for what it reads and writes):
//   GET  /v1/models              the one model, named after its file, with its context (max_model_len)
//   POST /v1/chat/completions    replies, streamed as server-sent events with "stream": true
//   GET  /health                 {"status": "ok"}
// One request at a time: the next waits in the listen queue. Consecutive requests that extend the same
// conversation reuse the engine's work (src/chat_session.hpp). A client that disconnects stops its stream.
//
// Defaults: 127.0.0.1:9990 (dllama-api's port); --host 0.0.0.0 listens on every interface. --api-key makes
// requests carry "Authorization: Bearer KEY". Thinking goes to reasoning_content; --think-inline puts it
// in content as <think>...</think> instead, for clients that expect that. Sampling defaults to the model's
// generation_config.json; requests and the generation flags (as pim-run's, src/cli.hpp) override it.
//
// Qwen4-35B-A3B on several nodes: the cluster flags of src/cli.hpp (--peers, --rank, --ngram, --placement) on every node with
// the same command line apart from --rank, the model path holding %d for each node's own file (pim-slice). Rank 0 serves; the
// others follow it until it exits.

#include "chat_session.hpp"
#include "cli.hpp"
#include "http.hpp"
#include "openai_api.hpp"

#include <chrono>
#include <csignal>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <string>

using namespace pi;

namespace {

double since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

std::string now() {
    char buf[32];
    const std::time_t t = std::time(nullptr);
    std::strftime(buf, sizeof buf, "%Y-%m-%d %H:%M:%S", std::localtime(&t));
    return buf;
}

const std::vector<std::pair<std::string, std::string>> kCors = {{"Access-Control-Allow-Origin", "*"}};

http::Response jsonResponse(int status, const json::Value &body) {
    http::Response r;
    r.status = status;
    r.contentType = "application/json; charset=utf-8";
    r.headers = kCors;
    r.body = json::serialize(body);
    return r;
}

struct Server {
    std::string modelId, apiKey;
    bool thinkInline = false;
    Engine &engine;
    ChatSession &session;
    SamplingParams defaults;
    ChatOptions chatDefaults; // the model's template: Qwen4's format and its preserve_thinking
    uint64_t requests = 0;
    std::mt19937_64 seeds{std::random_device{}()};

    std::string callId() {
        char buf[32];
        std::snprintf(buf, sizeof buf, "call_%016llx", static_cast<unsigned long long>(seeds()));
        return buf;
    }

    void handle(http::Connection &c, const http::Request &req) {
        if (req.method == "OPTIONS") {
            http::Response r;
            r.status = 204;
            r.contentType = "";
            r.headers = {{"Access-Control-Allow-Origin", "*"}, {"Access-Control-Allow-Methods", "GET, POST, OPTIONS"},
                {"Access-Control-Allow-Headers", "Content-Type, Authorization"}, {"Access-Control-Max-Age", "86400"}};
            c.send(r);
            return;
        }
        if (!apiKey.empty()) {
            const std::string *auth = req.header("authorization");
            if (!auth || *auth != "Bearer " + apiKey) {
                c.send(jsonResponse(401, openai::error("missing or wrong API key", "authentication_error")));
                return;
            }
        }
        const bool models = req.path == "/v1/models" || req.path == "/models";
        const bool chat = req.path == "/v1/chat/completions" || req.path == "/chat/completions";
        if (req.path == "/health" && req.method == "GET") {
            c.send(jsonResponse(200, json::Value::object({{"status", json::Value::string("ok")}})));
        } else if (models && req.method == "GET") {
            c.send(jsonResponse(200, json::Value::object({{"object", json::Value::string("list")},
                {"data", json::Value::array({json::Value::object({{"id", json::Value::string(modelId)},
                    {"object", json::Value::string("model")}, {"created", json::Value::number(0)},
                    {"owned_by", json::Value::string("pi-infer")},
                    {"max_model_len", json::Value::number(engine.maxContext())}})})}})));
        } else if (chat && req.method == "POST") {
            complete(c, req);
        } else if (models || chat || req.path == "/health") {
            c.send(jsonResponse(405, openai::error(req.method + " is not allowed on " + req.path, "invalid_request_error")));
        } else {
            c.send(jsonResponse(404, openai::error("no route " + req.path, "invalid_request_error")));
        }
    }

    void complete(http::Connection &c, const http::Request &req) {
        openai::ChatRequest request;
        try {
            request = openai::parseChatRequest(json::parse(req.body));
        } catch (const json::Error &e) {
            c.send(jsonResponse(400, openai::error(std::string("the body is not JSON: ") + e.what(), "invalid_request_error")));
            return;
        } catch (const openai::BadRequest &e) {
            c.send(jsonResponse(400, openai::error(e.what(), "invalid_request_error")));
            return;
        }
        request.options.format = chatDefaults.format;
        request.options.preserveThinking = request.options.preserveThinking || chatDefaults.preserveThinking;
        const std::string id = "chatcmpl-" + std::to_string(++requests);
        const int64_t created = int64_t(std::time(nullptr));
        const SamplingParams sampling = openai::samplingFor(request, defaults, seeds());
        Sampler sampler(sampling);
        const int maxTokens = request.maxTokens.value_or(engine.maxContext());
        const JsonSchema *format = request.format ? &*request.format : nullptr;
        std::string ignored;
        for (const std::string &f : request.ignored) ignored += (ignored.empty() ? " (ignored: " : ", ") + f;
        if (!ignored.empty()) ignored += ")";
        std::printf("%s %s: %zu messages, %zu tools, %s, thinking %s%s%s%s\n", now().c_str(), id.c_str(), request.messages.size(),
            request.options.tools.size(), describe(sampling).c_str(), request.options.enableThinking ? "on" : "off",
            format ? ", JSON reply" : "", request.stream ? ", streamed" : "", ignored.c_str());
        std::fflush(stdout);

        ChatSession::Stats stats;
        AssistantReply reply;
        const auto start = std::chrono::steady_clock::now();
        bool streaming = false, clientGone = false;
        size_t toolCalls = 0;
        try {
            if (!request.stream) {
                reply = session.reply(request.messages, request.options, sampler, maxTokens,
                    [](std::string_view, bool) { return true; }, &stats, format);
                if (request.tools()) {
                    reply = parseAssistantReply("<think>" + reply.thinking.value_or("") + "</think>" + reply.content, request.options.tools);
                    for (ToolCall &call : reply.toolCalls) call.id = callId();
                }
                if (thinkInline && reply.thinking) reply.content = "<think>" + *reply.thinking + "</think>" + reply.content, reply.thinking.reset();
                c.send(jsonResponse(200, openai::completion(id, created, modelId, reply, stats)));
                toolCalls = reply.toolCalls.size();
            } else {
                std::vector<std::pair<std::string, std::string>> headers = kCors;
                headers.emplace_back("Cache-Control", "no-cache");
                streaming = true;
                if (!c.beginStream(200, "text/event-stream; charset=utf-8", headers)) return;
                const auto send = [&](const json::Value &delta) {
                    if (!clientGone) clientGone = !c.write(openai::chunkEvent(id, created, modelId, delta, nullptr));
                };
                send(json::Value::object({{"role", json::Value::string("assistant")}, {"content", json::Value::string("")}}));
                ToolCallStream calls(request.options.tools);
                const auto sendAnswer = [&](const std::vector<ToolCallStream::Event> &events) {
                    for (const ToolCallStream::Event &e : events) {
                        if (!e.call) {
                            send(json::Value::object({{"content", json::Value::string(e.text)}}));
                            continue;
                        }
                        ToolCall call = *e.call;
                        call.id = callId();
                        send(openai::toolCallDelta(toolCalls++, call));
                    }
                };
                bool inThinking = false;
                reply = session.reply(request.messages, request.options, sampler, maxTokens, [&](std::string_view text, bool thinking) {
                    if (thinkInline && thinking != inThinking) {
                        send(json::Value::object({{"content", json::Value::string(thinking ? "<think>" : "</think>")}}));
                        inThinking = thinking;
                    }
                    if (thinking) send(json::Value::object({{thinkInline ? "content" : "reasoning_content", json::Value::string(std::string(text))}}));
                    else if (request.tools()) sendAnswer(calls.feed(text));
                    else send(json::Value::object({{"content", json::Value::string(std::string(text))}}));
                    return !clientGone;
                }, &stats, format);
                if (thinkInline && inThinking) send(json::Value::object({{"content", json::Value::string("</think>")}}));
                if (request.tools()) sendAnswer(calls.finish());
                if (!clientGone) {
                    std::string tail = openai::chunkEvent(id, created, modelId, json::Value::object({}),
                        openai::finishReason(stats.finish, toolCalls > 0).c_str());
                    if (request.includeUsage) tail += openai::usageEvent(id, created, modelId, stats);
                    c.write(tail + "data: [DONE]\n\n");
                }
            }
        } catch (const std::exception &e) {
            // the conversation does not fit, or the engine failed: an error the client can read
            std::printf("%s %s: error: %s\n", now().c_str(), id.c_str(), e.what());
            std::fflush(stdout);
            if (!streaming) c.send(jsonResponse(400, openai::error(e.what(), "invalid_request_error")));
            else c.write("data: " + json::serialize(openai::error(e.what(), "server_error")) + "\n\ndata: [DONE]\n\n");
            return;
        }
        std::printf("%s %s: %zu prompt tokens (%zu reused, %.1f s), %zu generated at %.1f tok/s, %s%s, %.1f s\n",
            now().c_str(), id.c_str(), stats.promptTokens, stats.reusedTokens, stats.prefillSeconds, stats.generatedTokens,
            stats.generateSeconds > 0 ? double(stats.generatedTokens) / stats.generateSeconds : 0.0,
            openai::finishReason(stats.finish, toolCalls > 0).c_str(), clientGone ? " (client gone)" : "", since(start));
        std::fflush(stdout);
    }
};

} // namespace

int main(int argc, char **argv) {
    std::string modelPath, host = "127.0.0.1", apiKey;
    int port = 9990;
    bool thinkInline = false;
    GenerationFlags flags;
    ClusterFlags cluster;
    try {
        for (int i = 1; i < argc; i++) {
            const std::string arg = argv[i];
            if (arg == "--host" && i + 1 < argc) host = argv[++i];
            else if (arg == "--port" && i + 1 < argc) port = std::stoi(argv[++i]);
            else if (arg == "--api-key" && i + 1 < argc) apiKey = argv[++i];
            else if (arg == "--think-inline") thinkInline = true;
            else if (flags.parse(argc, argv, i) || cluster.parse(argc, argv, i)) continue;
            else if (modelPath.empty()) modelPath = arg;
            else throw std::runtime_error("unexpected argument: " + arg);
        }
        if (modelPath.empty()) {
            std::fprintf(stderr, "usage: pim-serve <model.pim> [--host ADDRESS] [--port N] [--api-key KEY] [--think-inline] %s %s\n",
                GenerationFlags::kUsage, ClusterFlags::kUsage);
            return 2;
        }
        std::signal(SIGPIPE, SIG_IGN);
        const ModelFile model(cluster.modelPath(modelPath));
        const Tokenizer tok = Tokenizer::fromJsonText(model.file("tokenizer.json"));
        const std::string_view *chatTemplate = model.findFile("chat_template.jinja");
        if (!chatTemplate || !isKnownChatTemplate(*chatTemplate))
            std::fprintf(stderr, "warning: the model's chat template is not the one src/chat.hpp implements\n");
        const json::Value generation = generationConfig(model);
        EngineSetup setup = createEngineSetup(model, flags.engine, cluster);
        if (setup.follower()) {
            setup.follow();
            return 0;
        }
        const std::unique_ptr<Engine> &engine = setup.engine;
        ChatSession session(*engine, tok, eosTokens(generation));
        Server server{std::filesystem::path(modelPath).filename().string(), apiKey, thinkInline, *engine, session,
            flags.sampling(generation), chatOptionsFor(model)};
        http::Server listener(host, port);
        std::printf("%s serving %s on http://%s:%d/v1 (context %d, %s)\n", now().c_str(), server.modelId.c_str(),
            host.c_str(), listener.port(), engine->maxContext(), describe(server.defaults).c_str());
        std::fflush(stdout);
        for (;;) {
            http::Connection c(listener.accept());
            http::Request req;
            try {
                if (!c.read(req, 16 << 20)) continue;
            } catch (const http::Error &e) {
                c.send(jsonResponse(e.status, openai::error(e.what(), "invalid_request_error")));
                continue;
            }
            server.handle(c, req);
        }
    } catch (const std::exception &e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
