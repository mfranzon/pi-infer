#include "openai_api.hpp"
#include "test.hpp"

using namespace pi;

static openai::ChatRequest parse(const char *body) { return openai::parseChatRequest(json::parse(body)); }

static bool refused(const char *body) {
    try {
        parse(body);
    } catch (const openai::BadRequest &) {
        return true;
    }
    return false;
}

TEST(openai_parse_request) {
    openai::ChatRequest r = parse(R"({"messages": [{"role": "system", "content": "Be brief."},
        {"role": "user", "content": [{"type": "text", "text": "Hi"}]}], "stream": true,
        "stream_options": {"include_usage": true}, "max_tokens": 50, "temperature": 0, "top_p": 0.9, "seed": 3,
        "model": "anything", "tools": [], "stop": ["x"]})");
    CHECK(r.messages.size() == 2 && r.messages[1].content == "Hi" && r.stream && r.includeUsage);
    CHECK(r.maxTokens == 50 && r.temperature == 0.0f && r.topP == 0.9f && r.seed == 3u && r.options.enableThinking);
    CHECK(r.ignored == std::vector<std::string>({"tools", "stop"}));
    CHECK(parse(R"({"messages": [{"role": "user", "content": "x"}], "max_completion_tokens": 7, "max_tokens": 9})").maxTokens == 7);

    // every way clients turn thinking off
    CHECK(!parse(R"({"messages": [{"role": "user", "content": "x"}], "reasoning_effort": "none"})").options.enableThinking);
    CHECK(!parse(R"({"messages": [{"role": "user", "content": "x"}], "chat_template_kwargs": {"enable_thinking": false}})")
               .options.enableThinking);
    CHECK(!parse(R"({"messages": [{"role": "user", "content": "x"}], "enable_thinking": false})").options.enableThinking);
    CHECK(parse(R"({"messages": [{"role": "user", "content": "x"}], "reasoning_effort": "low"})").options.enableThinking);

    // a JSON reply is asked for in words, on the last user message
    r = parse(R"({"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
        {"role": "user", "content": "c"}], "response_format": {"type": "json_schema",
        "json_schema": {"name": "n", "schema": {"type": "object"}}}})");
    CHECK(r.messages[0].content == "a" && r.messages[2].content.rfind("c\n\nReply with only a JSON object", 0) == 0);
    CHECK(r.messages[2].content.find("{\"type\":\"object\"}") != std::string::npos);

    CHECK(refused("[]"));
    CHECK(refused(R"({"messages": []})"));
    CHECK(refused(R"({"messages": [{"content": "no role"}]})"));
    CHECK(refused(R"({"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]})"));
    CHECK(refused(R"({"messages": [{"role": "tool", "content": "x"}]})"));
    CHECK(refused(R"({"messages": [{"role": "user", "content": [{"type": "image_url"}]}]})"));
    CHECK(refused(R"({"messages": [{"role": "user", "content": "x"}], "max_tokens": 0})"));
    CHECK(refused(R"({"messages": [{"role": "user", "content": "x"}], "max_tokens": 1.5})"));
    CHECK(refused(R"({"messages": [{"role": "user", "content": "x"}], "temperature": "hot"})"));
    CHECK(refused(R"({"messages": [{"role": "user", "content": "x"}], "top_p": 0})"));
    CHECK(refused(R"({"messages": [{"role": "user", "content": "x"}], "n": 2})"));
    CHECK(refused(R"({"messages": [{"role": "user", "content": "x"}], "stream": "yes"})"));
}

TEST(openai_responses) {
    ChatSession::Stats stats;
    stats.promptTokens = 10, stats.reusedTokens = 4, stats.generatedTokens = 3;
    stats.finish = ChatSession::Stats::Finish::Length;
    AssistantReply reply{std::string("hmm"), "Hi!"};
    const std::string c = json::serialize(openai::completion("chatcmpl-1", 5, "m.pim", reply, stats));
    CHECK(c == R"({"id":"chatcmpl-1","object":"chat.completion","created":5,"model":"m.pim","choices":[{"index":0,)"
               R"("message":{"role":"assistant","content":"Hi!","reasoning_content":"hmm"},"finish_reason":"length"}],)"
               R"("usage":{"prompt_tokens":10,"completion_tokens":3,"total_tokens":13,"prompt_tokens_details":{"cached_tokens":4}}})");
    const std::string e = openai::chunkEvent("id", 5, "m", json::Value::object({{"content", json::Value::string("a\"b")}}), nullptr);
    CHECK(e == "data: {\"id\":\"id\",\"object\":\"chat.completion.chunk\",\"created\":5,\"model\":\"m\",\"choices\":[{\"index\":0,"
               "\"delta\":{\"content\":\"a\\\"b\"},\"finish_reason\":null}]}\n\n");
    CHECK(openai::usageEvent("id", 5, "m", stats).find("\"choices\":[],\"usage\":{\"prompt_tokens\":10") != std::string::npos);
    CHECK(openai::finishReason(ChatSession::Stats::Finish::Cancelled) == "length");
}
