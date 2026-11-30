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
    CHECK(r.ignored == std::vector<std::string>({"stop"}) && !r.tools());
    CHECK(parse(R"({"messages": [{"role": "user", "content": "x"}], "max_completion_tokens": 7, "max_tokens": 9})").maxTokens == 7);

    // every way clients turn thinking off
    CHECK(!parse(R"({"messages": [{"role": "user", "content": "x"}], "reasoning_effort": "none"})").options.enableThinking);
    CHECK(!parse(R"({"messages": [{"role": "user", "content": "x"}], "chat_template_kwargs": {"enable_thinking": false}})")
               .options.enableThinking);
    CHECK(!parse(R"({"messages": [{"role": "user", "content": "x"}], "enable_thinking": false})").options.enableThinking);
    CHECK(parse(R"({"messages": [{"role": "user", "content": "x"}], "reasoning_effort": "low"})").options.enableThinking);

    // a JSON reply is asked for in words, on the last user message, and enforced
    r = parse(R"({"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
        {"role": "user", "content": "c"}], "response_format": {"type": "json_schema",
        "json_schema": {"name": "n", "schema": {"type": "object", "properties": {"x": {"type": "string",
        "format": "email"}}}}}})");
    CHECK(r.messages[0].content == "a" && r.messages[2].content.rfind("c\n\nReply with only JSON", 0) == 0);
    CHECK(r.messages[2].content.find("{\"type\":\"object\",") != std::string::npos);
    CHECK(r.format && JsonMatcher(*r.format).accepts("{\"x\"") && !JsonMatcher(*r.format).accepts("{\"y\""));
    CHECK(r.ignored.size() == 1 && r.ignored[0] == "response_format: format is not enforced");
    r = parse(R"({"messages": [{"role": "user", "content": "x"}], "response_format": {"type": "json_object"}})");
    CHECK(r.format && JsonMatcher(*r.format).accepts("{") && !JsonMatcher(*r.format).accepts("["));
    CHECK(!parse(R"({"messages": [{"role": "user", "content": "x"}], "response_format": {"type": "text"}})").format);
    // with tools the reply may be a call: only asked for
    r = parse(R"({"messages": [{"role": "user", "content": "x"}], "response_format": {"type": "json_object"},
        "tools": [{"type": "function", "function": {"name": "f"}}]})");
    CHECK(!r.format && r.messages[0].content.find("JSON") != std::string::npos);
    CHECK(parse(R"({"messages": [{"role": "user", "content": "x"}], "response_format": {"type": "json_object"},
        "tools": [{"type": "function", "function": {"name": "f"}}], "tool_choice": "none"})").format);
    CHECK(refused(R"({"messages": [{"role": "user", "content": "x"}], "response_format": {"type": "json_schema",
        "json_schema": {"schema": {"type": "text"}}}})"));

    CHECK(refused("[]"));
    CHECK(refused(R"({"messages": []})"));
    CHECK(refused(R"({"messages": [{"content": "no role"}]})"));
    CHECK(refused(R"({"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]})"));
    CHECK(refused(R"({"messages": [{"role": "user", "content": "x"}], "tools": {}})"));
    CHECK(refused(R"({"messages": [{"role": "user", "content": "x"}], "tools": [{"type": "function"}]})"));
    CHECK(refused(R"({"messages": [{"role": "user", "content": [{"type": "image_url"}]}]})"));
    CHECK(refused(R"({"messages": [{"role": "user", "content": "x"}], "max_tokens": 0})"));
    CHECK(refused(R"({"messages": [{"role": "user", "content": "x"}], "max_tokens": 1.5})"));
    CHECK(refused(R"({"messages": [{"role": "user", "content": "x"}], "temperature": "hot"})"));
    CHECK(refused(R"({"messages": [{"role": "user", "content": "x"}], "top_p": 0})"));
    CHECK(refused(R"({"messages": [{"role": "user", "content": "x"}], "n": 2})"));
    CHECK(refused(R"({"messages": [{"role": "user", "content": "x"}], "stream": "yes"})"));
}

TEST(openai_tools) {
    // an agent loop's request: the tools, a call with its arguments as JSON text, its result
    openai::ChatRequest r = parse(R"({"messages": [{"role": "user", "content": "Weather?"},
        {"role": "assistant", "content": null, "tool_calls": [{"id": "call_1", "type": "function",
            "function": {"name": "get_weather", "arguments": "{\"city\": \"Rome\"}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "Sunny"}],
        "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
        "tool_choice": "auto"})");
    CHECK(r.tools() && r.ignored.empty());
    const std::string text = renderChat(r.messages, r.options);
    CHECK(text.find("<tools>\n{\"name\": \"get_weather\", \"parameters\": {\"type\": \"object\"}}\n</tools>") != std::string::npos);
    CHECK(text.find("<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n</function>\n</tool_call>") != std::string::npos);
    CHECK(text.find("<|im_start|>tool\n<tool_response>\nSunny\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>") != std::string::npos);
    // "none" leaves the tools out; "required" is not enforced
    CHECK(!parse(R"({"messages": [{"role": "user", "content": "x"}], "tool_choice": "none",
        "tools": [{"type": "function", "function": {"name": "f"}}]})").tools());
    r = parse(R"({"messages": [{"role": "user", "content": "x"}], "tool_choice": "required",
        "tools": [{"type": "function", "function": {"name": "f"}}]})");
    CHECK(r.tools() && r.ignored == std::vector<std::string>({"tool_choice"}));

    ChatSession::Stats stats;
    AssistantReply reply = parseAssistantReply("<think></think><tool_call>\n<function=f>\n<parameter=n>\n2\n</parameter>\n</function>\n</tool_call>",
        {json::parse(R"({"type": "function", "function": {"name": "f", "parameters": {"properties": {"n": {"type": "integer"}}}}})")});
    reply.toolCalls[0].id = "call_x";
    const std::string c = json::serialize(openai::completion("chatcmpl-1", 5, "m.pim", reply, stats));
    CHECK(c.find(R"("message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_x","type":"function",)"
                 R"("function":{"name":"f","arguments":"{\"n\": 2}"}}]},"finish_reason":"tool_calls")") != std::string::npos);
    CHECK(json::serialize(openai::toolCallDelta(1, reply.toolCalls[0])) ==
        R"({"tool_calls":[{"index":1,"id":"call_x","type":"function","function":{"name":"f","arguments":"{\"n\": 2}"}}]})");
}

TEST(openai_responses) {
    ChatSession::Stats stats;
    stats.promptTokens = 10, stats.reusedTokens = 4, stats.generatedTokens = 3;
    stats.finish = ChatSession::Stats::Finish::Length;
    AssistantReply reply;
    reply.thinking = "hmm", reply.content = "Hi!";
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
