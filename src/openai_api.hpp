#pragma once

#include "chat.hpp"
#include "chat_session.hpp"
#include "json.hpp"
#include "json_grammar.hpp"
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
// the last user message and enforced by constrained decoding (src/json_grammar.hpp), except when the
// request has tools (the reply may call one instead): then it is only asked for. Tools: rendered into the system prompt as LFM3's
// template does, and the reply's <tool_call> regions come back as tool_calls (finish_reason "tool_calls"),
// arguments cast by the tool's schema as HF parse_response does; tool_choice "none" leaves the tools out,
// "required" or a named function are not enforced. Ignored: model, n (1), stop, parallel_tool_calls, and
// any other field.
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
    std::optional<JsonSchema> format; // the reply must be JSON that this allows
    bool tools() const { return !options.tools.empty(); } // parse tool calls out of the reply
    std::vector<std::string> ignored; // fields that were present but not acted on, for the log
};

ChatRequest parseChatRequest(const json::Value &body); // throws BadRequest

// The request's sampling over the model's defaults; `seed` when the request has none.
SamplingParams samplingFor(const ChatRequest &request, const SamplingParams &defaults, uint64_t seed);

std::string finishReason(ChatSession::Stats::Finish finish, bool toolCalls = false); // "stop" / "length" / "tool_calls"

// A reply's tool calls need ids (callId) set. content is null when it is empty and there are calls.
json::Value completion(const std::string &id, int64_t created, const std::string &model, const AssistantReply &reply,
    const ChatSession::Stats &stats);
// A streamed call, complete in one delta: {"tool_calls": [{"index", "id", "type", "function": {"name", "arguments"}}]}
json::Value toolCallDelta(size_t index, const ToolCall &call);
// One server-sent event: "data: {chunk}\n\n". delta: {"role"}, {"content"} or {"reasoning_content"}.
std::string chunkEvent(const std::string &id, int64_t created, const std::string &model, const json::Value &delta,
    const char *finishReason);
std::string usageEvent(const std::string &id, int64_t created, const std::string &model, const ChatSession::Stats &stats);
json::Value usage(const ChatSession::Stats &stats);
json::Value error(const std::string &message, const char *type); // {"error": {...}}

} // namespace pi::openai
