#pragma once

#include "json.hpp"

#include <optional>
#include <string>
#include <string_view>
#include <vector>

// LFM3's chat format, written out by hand from its chat_template.jinja (no Jinja engine) and checked
// against HF apply_chat_template (tests/data/lfm3-chat.json, tools/gen-chat-fixtures.py):
//
//   <|startoftext|>[<|im_start|>system\n{system}[\n\n]<tools>\n{tool}\n...</tools><|im_end|>\n]
//   <|im_start|>{role}\n{content}<|im_end|>\n ...
//   <|im_start|>assistant\n{content}<tool_call>\n<function=f>\n<parameter=k>\n{v}\n</parameter>\n</function>\n</tool_call>
//   <|im_start|>tool\n<tool_response>\n{result}\n</tool_response><|im_end|>\n
//   <|im_start|>assistant\n<think>            generation prompt, thinking on
//   <|im_start|>assistant\n<think></think>    thinking off
//
// Each tool is its function's JSON, as Python's json.dumps writes it. Assistant turns before the last user
// turn lose their thinking: "<think></think>" + the answer (the text after any "</think>" in it, trimmed).
// Turns after it (an agent loop's calls and results) keep it as "<think>{thinking}</think>{content}".
// Consecutive tool results with the same tool_call_id share one <tool_response>, one part per line.
// Not supported (they throw): images and video, tool_reference parts and additional_tools (tool search).
namespace pi {

struct ToolCall {
    std::string id;        // OpenAI's call id; not rendered
    std::string name;
    json::Value arguments; // an object, or null for none
};

struct ChatMessage {
    ChatMessage() = default;
    ChatMessage(std::string role, std::string content, std::optional<std::string> thinking = std::nullopt)
        : role(std::move(role)), content(std::move(content)), thinking(std::move(thinking)) {}

    std::string role;
    std::string content;
    // Assistant thinking (HF: thinking, reasoning or reasoning_content); nullopt when the message has none.
    std::optional<std::string> thinking;
    // The template looks for "</think>" (assistant) and "<tool_response>" (tool) in string content only;
    // content given as a list of parts never matches. Kept to render that case as HF does.
    bool contentIsString = true;
    std::vector<ToolCall> toolCalls; // assistant
    std::string toolCallId;          // tool
    std::vector<std::string> toolParts; // tool: the content's parts, for results merged into one response
};

struct ChatOptions {
    bool addGenerationPrompt = true;
    bool enableThinking = true;
    bool preserveThinking = false; // keep the thinking of every assistant turn
    std::vector<json::Value> tools; // OpenAI style {"type": "function", "function": {...}} or the function itself
};

std::string renderChat(const std::vector<ChatMessage> &messages, const ChatOptions &options = {});

// OpenAI / HF style messages: [{"role", "content": string | [{"type": "text", "text"}] | null,
// "reasoning_content" | "reasoning" | "thinking", "tool_calls": [{"id", "function": {"name", "arguments"}}],
// "tool_call_id"}]. Arguments may be a JSON string, as OpenAI sends them (HF wants an object).
std::vector<ChatMessage> chatMessagesFromJson(const json::Value &messages);

// A generated assistant reply split as LFM3's response template does (HF parse_response): "<think>\n?"
// {thinking} "</think>\s*", then the content with "<tool_call>\s*<function={name}>" ... "</tool_call>\s*"
// regions, each "<parameter={key}>\n?{value}\n?</parameter>" an argument. Thinking and content are
// trimmed; content around tool calls keeps only the text after the last one, as HF does. Without
// "</think>" (still thinking, or cut off) everything after "<think>" is thinking. `text` is what follows
// "<|im_start|>assistant\n", the generation prompt's "<think>" included. With `tools`, arguments are cast
// by the tool's schema as HF does ("7" becomes 7 for an integer); otherwise they stay strings.
struct AssistantReply {
    std::optional<std::string> thinking; // nullopt when empty
    std::string content;
    std::vector<ToolCall> toolCalls;
};
AssistantReply parseAssistantReply(std::string_view text, const std::vector<json::Value> &tools = {});

// Splits a streamed answer (the content after the thinking) into text and tool calls as they complete:
// text is passed on at once, except what could still be the start of a "<tool_call>".
class ToolCallStream {
public:
    explicit ToolCallStream(std::vector<json::Value> tools) : tools_(std::move(tools)) {}
    struct Event {
        std::string text;             // content, when !call
        std::optional<ToolCall> call; // a complete call (id left empty)
    };
    std::vector<Event> feed(std::string_view text);
    std::vector<Event> finish(); // the end of the reply: what was held back, a call cut off
    size_t calls() const { return calls_; }

private:
    std::vector<json::Value> tools_;
    std::string buffer_;
    bool inCall_ = false, afterCall_ = false;
    size_t calls_ = 0;
    void call(std::vector<Event> &events, std::string_view text);
};

// Whether `chatTemplate` is the chat_template.jinja this code implements (byte for byte).
bool isKnownChatTemplate(std::string_view chatTemplate);

} // namespace pi
