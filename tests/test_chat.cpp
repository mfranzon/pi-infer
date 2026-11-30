#include "chat.hpp"
#include "test.hpp"

#include <fstream>
#include <sstream>

using namespace pi;

static json::Value readJson(const char *path) {
    std::ifstream in(path);
    std::stringstream text;
    text << in.rdbuf();
    return json::parse(text.str());
}

// Against HF apply_chat_template with LFM3's template (tests/data/lfm3-chat.json, tools/gen-chat-fixtures.py).
TEST(chat_matches_hf) {
    const json::Value fixtures = readJson("tests/data/lfm3-chat.json");
    size_t cases = 0;
    for (const json::Value &c : fixtures["cases"].asArray()) {
        ChatOptions options;
        const json::Value &o = c["options"];
        if (const json::Value *v = o.find("add_generation_prompt")) options.addGenerationPrompt = v->asBool();
        if (const json::Value *v = o.find("enable_thinking")) options.enableThinking = v->asBool();
        if (const json::Value *v = o.find("preserve_thinking")) options.preserveThinking = v->asBool();
        const std::string got = renderChat(chatMessagesFromJson(c["messages"]), options);
        if (got != c["text"].asString()) std::fprintf(stderr, "case %zu:\n  got  %s\n  want %s\n", cases, got.c_str(), c["text"].asString().c_str());
        CHECK(got == c["text"].asString());
        cases++;
    }
    CHECK(cases == 84);
}

TEST(chat_rejects_unsupported) {
    CHECK_THROWS(chatMessagesFromJson(json::parse(R"([{"role": "tool", "content": "x"}])")));
    CHECK_THROWS(chatMessagesFromJson(json::parse(R"([{"role": "assistant", "content": "", "tool_calls": []}])")));
    CHECK_THROWS(chatMessagesFromJson(json::parse(R"([{"role": "user", "content": [{"type": "image"}]}])")));
}

TEST(chat_parse_reply) {
    AssistantReply r = parseAssistantReply("<think>\nLet me see.</think>\n\nThe answer.");
    CHECK(r.thinking == "Let me see." && r.content == "The answer.");
    r = parseAssistantReply("<think></think>Just this.");
    CHECK(r.thinking == "" && r.content == "Just this.");
    r = parseAssistantReply("<think>still going");
    CHECK(r.thinking == "still going" && r.content.empty());
    r = parseAssistantReply("No tags.");
    CHECK(!r.thinking && r.content == "No tags.");
}
