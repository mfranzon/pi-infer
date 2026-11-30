#pragma once

#include "json.hpp"

#include <optional>
#include <string>
#include <string_view>
#include <vector>

// LFM3's chat format, written out by hand from its chat_template.jinja (no Jinja engine) and checked
// against HF apply_chat_template (tests/data/lfm3-chat.json, tools/gen-chat-fixtures.py):
//
//   <|startoftext|>[<|im_start|>system\n{system}<|im_end|>\n]
//   <|im_start|>{role}\n{content}<|im_end|>\n ...
//   <|im_start|>assistant\n<think>            generation prompt, thinking on
//   <|im_start|>assistant\n<think></think>    thinking off
//
// Assistant turns before the last user turn lose their thinking: "<think></think>" + the answer (the text
// after any "</think>" in it, trimmed). Turns after it keep it as "<think>{thinking}</think>{content}".
// Not supported yet: tools and tool turns, images and video (they throw).
namespace pi {

struct ChatMessage {
    std::string role;
    std::string content;
    // Assistant thinking (HF: thinking, reasoning or reasoning_content); nullopt when the message has none.
    std::optional<std::string> thinking;
    // The template looks for "</think>" in string content only; content given as a list of parts never
    // matches. Kept to render that case as HF does.
    bool contentIsString = true;
};

struct ChatOptions {
    bool addGenerationPrompt = true;
    bool enableThinking = true;
    bool preserveThinking = false; // keep the thinking of every assistant turn
};

std::string renderChat(const std::vector<ChatMessage> &messages, const ChatOptions &options = {});

// OpenAI / HF style messages: [{"role", "content": string | [{"type": "text", "text"}] | null,
// "reasoning_content" | "reasoning" | "thinking"}].
std::vector<ChatMessage> chatMessagesFromJson(const json::Value &messages);

// A generated assistant reply split as LFM3's response template does: "<think>\n?" {thinking} "</think>\s*"
// {content}. `text` is what follows "<|im_start|>assistant\n", the generation prompt's "<think>" included.
// Without "</think>" (still thinking, or cut off) everything after "<think>" is thinking.
struct AssistantReply {
    std::optional<std::string> thinking;
    std::string content;
};
AssistantReply parseAssistantReply(std::string_view text);

// Whether `chatTemplate` is the chat_template.jinja this code implements (byte for byte).
bool isKnownChatTemplate(std::string_view chatTemplate);

} // namespace pi
