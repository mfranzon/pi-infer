#pragma once

#include "chat.hpp"
#include "chat_session.hpp"
#include "json.hpp"
#include "sampler.hpp"

#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

// The OpenAI chat-completions protocol as pim-serve speaks it (tools/pim-serve.cpp): requests parsed into
// what ChatSession needs, replies and stream chunks written as OpenAI's API (and llama-server, vLLM) write
// them. Thinking goes to reasoning_content, apart from the answer.
//
// Read from a request: messages; stream, stream_options.include_usage; max_tokens / max_completion_tokens;
// temperature, top_p, top_k, repetition_penalty, seed (absent: the model's generation_config.json);
// thinking off with reasoning_effort "none", chat_template_kwargs.enable_thinking false or a top-level
// enable_thinking false. response_format (json_object / json_schema) is asked for in words at the end of
// the last user message: the reply is not constrained. Ignored: model, n (1), stop, tools and tool_choice
// (the model answers in text; turns with tool calls or tool results are refused), and any other field.
namespace pi::openai {

struct BadRequest : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct ChatRequest {
    std::vector<ChatMessage> messages;
    ChatOptions options;
    bool stream = false, includeUsage = false;
    std::optional<int> maxTokens;
    std::optional<float> temperature, topP, repetitionPenalty;
    std::optional<int> topK;
    std::optional<uint64_t> seed;
    std::vector<std::string> ignored; // fields that were present but not acted on, for the log
};

ChatRequest parseChatRequest(const json::Value &body); // throws BadRequest

// The request's sampling over the model's defaults; `seed` when the request has none.
SamplingParams samplingFor(const ChatRequest &request, const SamplingParams &defaults, uint64_t seed);

std::string finishReason(ChatSession::Stats::Finish finish); // "stop" / "length"

json::Value completion(const std::string &id, int64_t created, const std::string &model, const AssistantReply &reply,
    const ChatSession::Stats &stats);
// One server-sent event: "data: {chunk}\n\n". delta: {"role"}, {"content"} or {"reasoning_content"}.
std::string chunkEvent(const std::string &id, int64_t created, const std::string &model, const json::Value &delta,
    const char *finishReason);
std::string usageEvent(const std::string &id, int64_t created, const std::string &model, const ChatSession::Stats &stats);
json::Value usage(const ChatSession::Stats &stats);
json::Value error(const std::string &message, const char *type); // {"error": {...}}

} // namespace pi::openai
