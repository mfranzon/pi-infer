#include "chat.hpp"

#include <cstdint>
#include <stdexcept>

namespace pi {

namespace {

const std::string kBos = "<|startoftext|>";

bool isSpace(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'; }

std::string trim(std::string_view s) {
    size_t a = 0, b = s.size();
    while (a < b && isSpace(s[a])) a++;
    while (b > a && isSpace(s[b - 1])) b--;
    return std::string(s.substr(a, b - a));
}

// The template's parse_content, for the content this code supports.
std::string contentText(const json::Value &content, const std::string &role) {
    if (content.isNull()) return "";
    if (content.isString()) return content.asString();
    const auto part = [&](const json::Value &item) -> std::string {
        if (item.isString()) return item.asString();
        if (item.isObject()) {
            const json::Value *type = item.find("type");
            if (type && type->isString() && type->asString() == "text") {
                const json::Value *text = item.find("text");
                return text && text->isString() ? text->asString() : "";
            }
        }
        throw std::runtime_error("chat: only text content is supported (" + role + " message)");
    };
    if (content.isObject()) return part(content);
    if (content.isArray()) {
        std::string out;
        for (const json::Value &item : content.asArray()) out += part(item);
        return out;
    }
    throw std::runtime_error("chat: unsupported content in a " + role + " message");
}

} // namespace

std::vector<ChatMessage> chatMessagesFromJson(const json::Value &messages) {
    std::vector<ChatMessage> out;
    for (const json::Value &m : messages.asArray()) {
        ChatMessage msg;
        msg.role = m["role"].asString();
        if (msg.role == "tool" || m.find("tool_calls")) throw std::runtime_error("chat: tools are not supported yet");
        const json::Value *content = m.find("content");
        if (content) msg.content = contentText(*content, msg.role);
        msg.contentIsString = !content || content->isString() || content->isNull();
        // the template takes the first of these that is defined, even if null
        for (const char *key : {"thinking", "reasoning", "reasoning_content"})
            if (const json::Value *t = m.find(key)) {
                msg.thinking = t->isNull() ? "" : t->asString();
                break;
            }
        out.push_back(std::move(msg));
    }
    return out;
}

std::string renderChat(const std::vector<ChatMessage> &all, const ChatOptions &options) {
    std::string out = kBos;
    size_t first = 0;
    if (!all.empty() && all[0].role == "system") {
        if (!all[0].content.empty()) out += "<|im_start|>system\n" + all[0].content + "<|im_end|>\n";
        first = 1;
    }
    size_t lastUser = SIZE_MAX; // none: every assistant turn is after it
    for (size_t i = first; i < all.size(); i++)
        if (all[i].role == "user") lastUser = i;

    for (size_t i = first; i < all.size(); i++) {
        const ChatMessage &m = all[i];
        if (m.role == "tool") throw std::runtime_error("chat: tools are not supported yet");
        out += "<|im_start|>" + m.role + "\n";
        if (m.role != "assistant") {
            out += m.content + "<|im_end|>\n";
            continue;
        }
        const bool keep = options.preserveThinking || lastUser == SIZE_MAX || i > lastUser;
        if (m.thinking && keep) out += "<think>" + *m.thinking + "</think>";
        else if (keep && !(m.contentIsString && m.content.find("</think>") != std::string::npos)) out += "<think></think>";
        std::string content = m.content;
        if (!keep) {
            const size_t end = content.rfind("</think>");
            if (end != std::string::npos) content = trim(std::string_view(content).substr(end + 8));
            content = "<think></think>" + content;
        }
        out += content + "<|im_end|>\n";
    }
    if (options.addGenerationPrompt)
        out += options.enableThinking ? "<|im_start|>assistant\n<think>" : "<|im_start|>assistant\n<think></think>";
    return out;
}

AssistantReply parseAssistantReply(std::string_view text) {
    AssistantReply r;
    if (text.substr(0, 7) != "<think>") {
        r.content = std::string(text);
        return r;
    }
    text.remove_prefix(7);
    if (!text.empty() && text[0] == '\n') text.remove_prefix(1);
    const size_t end = text.find("</think>");
    if (end == std::string_view::npos) {
        r.thinking = std::string(text);
        return r;
    }
    r.thinking = std::string(text.substr(0, end));
    text.remove_prefix(end + 8);
    while (!text.empty() && isSpace(text[0])) text.remove_prefix(1);
    r.content = std::string(text);
    return r;
}

bool isKnownChatTemplate(std::string_view chatTemplate) {
    uint64_t h = 0xcbf29ce484222325ull; // FNV-1a
    for (unsigned char c : chatTemplate) h = (h ^ c) * 0x100000001b3ull;
    return h == 0x57456102e323105eull; // LFM3-1.7B's chat_template.jinja (12129 bytes)
}

} // namespace pi
