#include "openai_api.hpp"

namespace pi::openai {

namespace {

using json::Value;

const Value *field(const Value &body, const char *key) {
    const Value *v = body.find(key);
    return v && !v->isNull() ? v : nullptr;
}

double number(const Value &v, const char *key) {
    if (!v.isNumber()) throw BadRequest(std::string(key) + " must be a number");
    return v.asNumber();
}

bool boolean(const Value &v, const char *key) {
    if (!v.isBool()) throw BadRequest(std::string(key) + " must be true or false");
    return v.asBool();
}

} // namespace

ChatRequest parseChatRequest(const Value &body) {
    if (!body.isObject()) throw BadRequest("the body must be a JSON object");
    ChatRequest r;
    const Value *messages = field(body, "messages");
    if (!messages || !messages->isArray() || messages->size() == 0) throw BadRequest("messages must be a non-empty array");
    for (const Value &m : messages->asArray())
        if (!m.isObject() || !m.find("role") || !m["role"].isString()) throw BadRequest("every message needs a role");
    try {
        r.messages = chatMessagesFromJson(*messages);
    } catch (const json::Error &e) {
        throw BadRequest(std::string("messages: ") + e.what());
    } catch (const std::runtime_error &e) {
        throw BadRequest(e.what());
    }
    const auto &last = r.messages.back();
    if (last.role == "assistant") throw BadRequest("the last message is the assistant's: continuing a reply is not supported");

    if (const Value *v = field(body, "stream")) r.stream = boolean(*v, "stream");
    if (const Value *v = field(body, "stream_options"))
        if (const Value *u = v->isObject() ? field(*v, "include_usage") : nullptr) r.includeUsage = boolean(*u, "include_usage");
    for (const char *key : {"max_completion_tokens", "max_tokens"})
        if (const Value *v = field(body, key)) {
            const double n = number(*v, key);
            if (n < 1 || n != double(int64_t(n)) || n > 1e9) throw BadRequest(std::string(key) + " must be a positive integer");
            r.maxTokens = int(n);
            break;
        }
    if (const Value *v = field(body, "temperature")) r.temperature = float(number(*v, "temperature"));
    if (const Value *v = field(body, "top_p")) r.topP = float(number(*v, "top_p"));
    if (const Value *v = field(body, "top_k")) r.topK = int(number(*v, "top_k"));
    if (const Value *v = field(body, "repetition_penalty")) r.repetitionPenalty = float(number(*v, "repetition_penalty"));
    if (const Value *v = field(body, "seed")) {
        const double s = number(*v, "seed");
        r.seed = uint64_t(int64_t(s));
    }
    if (r.temperature && *r.temperature < 0) throw BadRequest("temperature must be >= 0");
    if (r.topP && !(*r.topP > 0 && *r.topP <= 1)) throw BadRequest("top_p must be in (0, 1]");
    if (r.topK && *r.topK < 0) throw BadRequest("top_k must be >= 0");
    if (r.repetitionPenalty && !(*r.repetitionPenalty > 0)) throw BadRequest("repetition_penalty must be > 0");
    if (const Value *v = field(body, "n"); v && number(*v, "n") != 1) throw BadRequest("n must be 1");

    // thinking off: any of the switches clients use
    if (const Value *v = field(body, "reasoning_effort"); v && v->isString() && v->asString() == "none")
        r.options.enableThinking = false;
    if (const Value *kwargs = field(body, "chat_template_kwargs"); kwargs && kwargs->isObject())
        if (const Value *v = field(*kwargs, "enable_thinking")) r.options.enableThinking = boolean(*v, "enable_thinking");
    if (const Value *v = field(body, "enable_thinking")) r.options.enableThinking = boolean(*v, "enable_thinking");

    // a JSON reply: asked for in words (the model has to know the schema), and enforced token by token
    if (const Value *format = field(body, "response_format"); format && format->isObject()) {
        const Value *type = field(*format, "type");
        const std::string kind = type && type->isString() ? type->asString() : "";
        std::string ask;
        if (kind == "json_object") {
            ask = "\n\nReply with only a JSON object, without code fences.";
            r.format = JsonSchema::anyObject();
        } else if (kind == "json_schema") {
            const Value *spec = field(*format, "json_schema");
            const Value *schema = spec && spec->isObject() ? field(*spec, "schema") : nullptr;
            ask = "\n\nReply with only JSON, without code fences" +
                (schema ? ", that matches this JSON schema:\n" + json::serialize(*schema) : std::string("."));
            try {
                r.format = schema ? JsonSchema::compile(*schema) : JsonSchema::anyObject();
            } catch (const json::Error &e) {
                throw BadRequest(std::string("response_format: ") + e.what());
            }
            for (const std::string &w : r.format->warnings()) r.ignored.push_back("response_format: " + w);
        } else if (kind != "text" && !kind.empty()) throw BadRequest("response_format type " + kind + " is not supported");
        if (!ask.empty()) {
            for (auto it = r.messages.rbegin(); it != r.messages.rend(); ++it)
                if (it->role == "user") {
                    it->content += ask;
                    break;
                }
        }
    }
    if (const Value *tools = field(body, "tools")) {
        if (!tools->isArray()) throw BadRequest("tools must be an array");
        for (const Value &t : tools->asArray()) {
            const Value *fn = t.isObject() ? t.find("function") : nullptr;
            if (!fn || !fn->isObject() || !fn->find("name") || !(*fn)["name"].isString())
                throw BadRequest("every tool needs a function with a name");
        }
        r.options.tools = tools->asArray();
    }
    if (const Value *choice = field(body, "tool_choice")) {
        if (choice->isString() && choice->asString() == "none") r.options.tools.clear();
        else if (!(choice->isString() && choice->asString() == "auto")) r.ignored.push_back("tool_choice");
    }
    if (r.format && r.tools()) { // the reply may call a tool instead: asked for in words only
        r.format.reset();
        r.ignored.push_back("response_format (not enforced with tools)");
    }
    for (const char *key : {"stop", "logprobs", "functions", "parallel_tool_calls"})
        if (field(body, key)) r.ignored.push_back(key);
    return r;
}

SamplingParams samplingFor(const ChatRequest &r, const SamplingParams &defaults, uint64_t seed) {
    SamplingParams p = defaults;
    if (r.temperature) p.temperature = *r.temperature;
    if (r.topP) p.topP = *r.topP;
    if (r.topK) p.topK = *r.topK;
    if (r.repetitionPenalty) p.repetitionPenalty = *r.repetitionPenalty;
    p.seed = r.seed ? *r.seed : seed;
    return p;
}

std::string finishReason(ChatSession::Stats::Finish finish, bool toolCalls) {
    if (finish != ChatSession::Stats::Finish::Stop) return "length";
    return toolCalls ? "tool_calls" : "stop";
}

namespace {

Value toolCallJson(const ToolCall &call) {
    return Value::object({{"id", Value::string(call.id)}, {"type", Value::string("function")},
        {"function", Value::object({{"name", Value::string(call.name)},
                         {"arguments", Value::string(json::dumpsPython(call.arguments.isNull() ? Value::object({}) : call.arguments))}})}});
}

} // namespace

Value toolCallDelta(size_t index, const ToolCall &call) {
    Value::Object c = toolCallJson(call).asObject();
    c.insert(c.begin(), {"index", Value::number(double(index))});
    return Value::object({{"tool_calls", Value::array({Value::object(std::move(c))})}});
}

Value usage(const ChatSession::Stats &s) {
    return Value::object({{"prompt_tokens", Value::number(double(s.promptTokens))},
        {"completion_tokens", Value::number(double(s.generatedTokens))},
        {"total_tokens", Value::number(double(s.promptTokens + s.generatedTokens))},
        {"prompt_tokens_details", Value::object({{"cached_tokens", Value::number(double(s.reusedTokens))}})}});
}

Value completion(const std::string &id, int64_t created, const std::string &model, const AssistantReply &reply,
    const ChatSession::Stats &stats) {
    const bool calls = !reply.toolCalls.empty();
    Value::Object message = {{"role", Value::string("assistant")},
        {"content", calls && reply.content.empty() ? Value() : Value::string(reply.content)}};
    if (reply.thinking && !reply.thinking->empty()) message.emplace_back("reasoning_content", Value::string(*reply.thinking));
    if (calls) {
        Value::Array list;
        for (const ToolCall &c : reply.toolCalls) list.push_back(toolCallJson(c));
        message.emplace_back("tool_calls", Value::array(std::move(list)));
    }
    return Value::object({{"id", Value::string(id)}, {"object", Value::string("chat.completion")},
        {"created", Value::number(double(created))}, {"model", Value::string(model)},
        {"choices", Value::array({Value::object({{"index", Value::number(0)}, {"message", Value::object(std::move(message))},
                        {"finish_reason", Value::string(finishReason(stats.finish, calls))}})})},
        {"usage", usage(stats)}});
}

std::string chunkEvent(const std::string &id, int64_t created, const std::string &model, const Value &delta,
    const char *finishReason) {
    const Value chunk = Value::object({{"id", Value::string(id)}, {"object", Value::string("chat.completion.chunk")},
        {"created", Value::number(double(created))}, {"model", Value::string(model)},
        {"choices", Value::array({Value::object({{"index", Value::number(0)}, {"delta", delta},
                        {"finish_reason", finishReason ? Value::string(finishReason) : Value()}})})}});
    return "data: " + json::serialize(chunk) + "\n\n";
}

std::string usageEvent(const std::string &id, int64_t created, const std::string &model, const ChatSession::Stats &stats) {
    const Value chunk = Value::object({{"id", Value::string(id)}, {"object", Value::string("chat.completion.chunk")},
        {"created", Value::number(double(created))}, {"model", Value::string(model)}, {"choices", Value::array({})},
        {"usage", usage(stats)}});
    return "data: " + json::serialize(chunk) + "\n\n";
}

Value error(const std::string &message, const char *type) {
    return Value::object({{"error", Value::object({{"message", Value::string(message)}, {"type", Value::string(type)},
                                        {"code", Value()}})}});
}

} // namespace pi::openai
