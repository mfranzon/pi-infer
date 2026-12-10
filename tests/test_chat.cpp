#include "chat.hpp"
#include "model_file.hpp"
#include "tokenizer.hpp"
#include "test.hpp"

#include <algorithm>
#include <fstream>
#include <optional>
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
        if (const json::Value *t = c.find("tools")) options.tools = t->asArray();
        const std::string got = renderChat(chatMessagesFromJson(c["messages"]), options);
        if (got != c["text"].asString()) std::fprintf(stderr, "case %zu:\n  got  %s\n  want %s\n", cases, got.c_str(), c["text"].asString().c_str());
        CHECK(got == c["text"].asString());
        cases++;
    }
    CHECK(cases == 152);
}

// Against HF parse_response with LFM3's response_template, with and without the tools' schemas.
TEST(chat_parse_matches_hf) {
    const json::Value fixtures = readJson("tests/data/lfm3-chat.json");
    size_t cases = 0;
    for (const json::Value &c : fixtures["parses"].asArray()) {
        const AssistantReply r = parseAssistantReply(c["text"].asString(), c["tools"].asArray());
        json::Value::Object got = {{"role", json::Value::string("assistant")}};
        if (r.thinking) got.emplace_back("reasoning_content", json::Value::string(*r.thinking));
        if (!r.content.empty()) got.emplace_back("content", json::Value::string(r.content));
        json::Value::Array calls;
        for (const ToolCall &call : r.toolCalls)
            calls.push_back(json::Value::object({{"type", json::Value::string("function")},
                {"function", json::Value::object({{"name", json::Value::string(call.name)}, {"arguments", call.arguments}})}}));
        if (!calls.empty()) got.emplace_back("tool_calls", json::Value::array(std::move(calls)));
        // HF puts content before tool_calls when both are present, whatever their order in the text
        std::sort(got.begin() + 1, got.end(), [](const auto &a, const auto &b) {
            const auto rank = [](const std::string &k) { return k == "reasoning_content" ? 0 : k == "content" ? 1 : 2; };
            return rank(a.first) < rank(b.first);
        });
        const std::string want = json::dumpsPython(c["parsed"]), have = json::dumpsPython(json::Value::object(got));
        if (have != want) std::fprintf(stderr, "parse %zu:\n  got  %s\n  want %s\n", cases, have.c_str(), want.c_str());
        CHECK(have == want);
        cases++;
    }
    CHECK(cases == 34);
}

TEST(chat_tool_call_stream) {
    const std::string reply = "Let me check.\n<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>\n"
                              "<tool_call>\n<function=g>\n</function>\n</tool_call>  \n";
    // fed whole, and one byte at a time
    for (size_t step : {reply.size(), size_t(1)}) {
        ToolCallStream stream({});
        std::string text;
        std::vector<ToolCall> calls;
        const auto take = [&](const std::vector<ToolCallStream::Event> &events) {
            for (const auto &e : events) {
                if (e.call) calls.push_back(*e.call);
                else {
                    CHECK(e.text.find('<') == std::string::npos); // no tag ever leaks into the text
                    text += e.text;
                }
            }
        };
        for (size_t i = 0; i < reply.size(); i += step) take(stream.feed(std::string_view(reply).substr(i, step)));
        take(stream.finish());
        CHECK(text == "Let me check.\n");
        CHECK(calls.size() == 2 && stream.calls() == 2);
        CHECK(calls[0].name == "f" && json::dumpsPython(calls[0].arguments) == R"({"a": "1"})");
        CHECK(calls[1].name == "g" && calls[1].arguments.size() == 0);
    }
    // a "<" that is not a call is passed on once it cannot be one; a call cut off still comes out
    ToolCallStream stream({});
    auto e = stream.feed("a <tool");
    CHECK(e.size() == 1 && e[0].text == "a ");
    e = stream.feed("s> b");
    CHECK(e.size() == 1 && e[0].text == "<tools> b");
    e = stream.feed("<tool_call>\n<function=f>\n<parameter=a>\n1");
    CHECK(e.empty());
    e = stream.finish();
    CHECK(e.size() == 1 && e[0].call && e[0].call->name == "f");
}

TEST(chat_rejects_unsupported) {
    CHECK_THROWS(chatMessagesFromJson(json::parse(R"([{"role": "user", "content": [{"type": "image"}]}])")));
    CHECK_THROWS(chatMessagesFromJson(json::parse(R"([{"role": "tool", "content": [{"type": "tool_reference", "name": "f"}]}])")));
    CHECK_THROWS(chatMessagesFromJson(json::parse(R"([{"role": "tool", "content": "x", "additional_tools": [{"name": "f"}]}])")));
    CHECK_THROWS(chatMessagesFromJson(json::parse(R"([{"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": "[1]"}}]}])")));
    CHECK_THROWS(chatMessagesFromJson(json::parse(R"([{"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": "{bad"}}]}])")));
}

// OpenAI sends arguments as JSON text; they render as the object would.
TEST(chat_tool_call_arguments_as_text) {
    const auto render = [](const char *messages) {
        ChatOptions options;
        options.addGenerationPrompt = false;
        return renderChat(chatMessagesFromJson(json::parse(messages)), options);
    };
    CHECK(render(R"([{"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": "{\"a\": 1.0, \"b\": [true]}"}}]}])") ==
        render(R"([{"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": {"a": 1.0, "b": [true]}}}]}])"));
    CHECK(render(R"([{"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": " {} "}}]}])") ==
        render(R"([{"role": "assistant", "tool_calls": [{"function": {"name": "f"}}]}])"));
}

TEST(chat_parse_reply) {
    AssistantReply r = parseAssistantReply("<think>\nLet me see.</think>\n\nThe answer.");
    CHECK(r.thinking == "Let me see." && r.content == "The answer.");
    r = parseAssistantReply("<think></think>Just this.");
    CHECK(!r.thinking && r.content == "Just this.");
    r = parseAssistantReply("<think>still going");
    CHECK(r.thinking == "still going" && r.content.empty());
    r = parseAssistantReply("No tags.");
    CHECK(!r.thinking && r.content == "No tags.");
}

// Qwen4's template against HF apply_chat_template (tests/data/qwen4-chat.json, tools/gen-qwen4-chat-fixtures.py): the
// text, the token ids (when the tokenizer is at hand: any Qwen4 .pim) and the conversations HF refuses.
TEST(chat_qwen4_matches_hf) {
    const json::Value fixtures = readJson("tests/data/qwen4-chat.json");
    std::optional<Tokenizer> tokenizer;
    if (std::ifstream("models/qwen4-t6-mixA.pim")) tokenizer = Tokenizer::fromJsonText(ModelFile("models/qwen4-t6-mixA.pim").file("tokenizer.json"));
    size_t cases = 0, errors = 0, ids = 0;
    for (const json::Value &c : fixtures["cases"].asArray()) {
        ChatOptions options = qwen4ChatOptions();
        const json::Value &o = c["options"];
        if (const json::Value *v = o.find("add_generation_prompt")) options.addGenerationPrompt = v->asBool();
        if (const json::Value *v = o.find("enable_thinking")) options.enableThinking = v->asBool();
        if (const json::Value *v = o.find("preserve_thinking")) options.preserveThinking = v->asBool();
        if (const json::Value *v = o.find("reasoning_effort")) options.reasoningEffort = v->asString();
        if (const json::Value *t = c.find("tools")) options.tools = t->asArray();
        if (c.find("error")) {
            CHECK_THROWS(renderChat(chatMessagesFromJson(c["messages"]), options));
            errors++;
            continue;
        }
        const std::string got = renderChat(chatMessagesFromJson(c["messages"]), options);
        if (got != c["text"].asString()) std::fprintf(stderr, "case %zu:\n  got  %s\n  want %s\n", cases, got.c_str(), c["text"].asString().c_str());
        CHECK(got == c["text"].asString());
        if (tokenizer) {
            std::vector<int32_t> want;
            for (const json::Value &id : c["ids"].asArray()) want.push_back(int32_t(id.asInt()));
            CHECK(tokenizer->encode(got) == want);
            ids++;
        }
        cases++;
    }
    std::printf("  %zu qwen4 conversations, %zu refused, %zu with ids\n", cases, errors, ids);
    CHECK(cases + errors == 266);
}
