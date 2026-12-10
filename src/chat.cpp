#include "chat.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace pi {

namespace {

using json::Value;

const std::string kBos = "<|startoftext|>";
const std::string kContinueTag = "CONTINUE_FINAL_MESSAGE_TAG "; // HF's continue_final_message marker

// Python's str.isspace() and the regex \s, for ASCII
bool isSpace(char c) { return c == ' ' || (c >= '\t' && c <= '\r') || (c >= '\x1c' && c <= '\x1f'); }

std::string trim(std::string_view s) {
    size_t a = 0, b = s.size();
    while (a < b && isSpace(s[a])) a++;
    while (b > a && isSpace(s[b - 1])) b--;
    return std::string(s.substr(a, b - a));
}

size_t skipSpace(std::string_view s, size_t i) {
    while (i < s.size() && isSpace(s[i])) i++;
    return i;
}

bool startsWith(std::string_view s, size_t at, std::string_view prefix) { return s.substr(at, prefix.size()) == prefix; }

// Python truthiness, as the template's `if x` sees a JSON value
bool truthy(const Value *v) {
    if (!v) return false;
    switch (v->type()) {
    case Value::Type::Null: return false;
    case Value::Type::Bool: return v->asBool();
    case Value::Type::Number: return v->asNumber() != 0;
    case Value::Type::String: return !v->asString().empty();
    default: return v->size() > 0;
    }
}

std::string typeOf(const Value &item) {
    const Value *type = item.isObject() ? item.find("type") : nullptr;
    return type && type->isString() ? type->asString() : "";
}

// parse_content for one mapping: text parts as their text, other mappings as JSON
std::string partText(const Value &item, const std::string &role) {
    const std::string type = typeOf(item);
    // HF's image and video, and OpenAI's media parts (the template would write those as JSON)
    if (type == "image" || type == "video" || type == "image_url" || type == "input_audio" || type == "file")
        throw std::runtime_error("chat: only text content is supported (" + role + " message)");
    if (type != "text") return json::dumpsPython(item);
    const Value *text = item.find("text");
    if (!truthy(text)) return "";
    if (!text->isString()) throw std::runtime_error("chat: a text part's text must be a string (" + role + " message)");
    return text->asString();
}

// The template's parse_content
std::string contentText(const Value &content, const std::string &role) {
    if (content.isNull()) return "";
    if (content.isString()) return content.asString();
    if (content.isObject()) return partText(content, role);
    if (content.isArray()) {
        std::string out;
        for (const Value &item : content.asArray()) out += item.isString() ? item.asString() : partText(item, role);
        return out;
    }
    return json::dumpsPython(content);
}

// One part of a tool result, as render_tool_response writes a list item
std::string toolPart(const Value &item) {
    if (item.isObject()) {
        const Value *result = item.find("result");
        if (typeOf(item) == "tool_reference" || (result && result->isObject() && result->find("tools")))
            throw std::runtime_error("chat: tool search results (tool_reference, result.tools) are not supported");
    }
    return contentText(item, "tool");
}

// The template's render_value: a tool call argument as text
std::string renderValue(const Value &v) {
    switch (v.type()) {
    case Value::Type::String: return v.asString();
    case Value::Type::Bool: return v.asBool() ? "true" : "false";
    case Value::Type::Null: return "null";
    case Value::Type::Number: return json::pythonNumber(v);
    default: return json::dumpsPython(v);
    }
}

std::string renderToolCalls(const std::vector<ToolCall> &calls) {
    std::string out;
    for (const ToolCall &call : calls) {
        if (!out.empty()) out += "\n\n";
        out += "<tool_call>\n<function=" + call.name + ">\n";
        if (call.arguments.isObject())
            for (const auto &[key, value] : call.arguments.asObject())
                out += "<parameter=" + key + ">\n" + renderValue(value) + "\n</parameter>\n";
        out += "</function>\n</tool_call>";
    }
    return out;
}

std::string toolResponse(const std::vector<std::string> &parts) {
    std::string out = "<tool_response>\n";
    for (size_t i = 0; i < parts.size(); i++) out += (i ? "\n" : "") + parts[i];
    return out + "\n</tool_response>";
}

// Qwen4's render_reasoning for a value that is not a string or null: parts as text, anything else as JSON
std::string renderReasoning(const Value &r) {
    if (!r.isArray()) return json::dumpsPython(r);
    std::string out;
    for (const Value &item : r.asArray()) {
        if (item.isString()) out += item.asString();
        else if (item.isObject() && (!item.find("type") || item["type"].isNull() || typeOf(item) == "text")) {
            const Value *text = item.find("text");
            out += truthy(text) && text->isString() ? text->asString() : "";
        } else out += json::dumpsPython(item);
    }
    return out;
}

ToolCall toolCallFromJson(const Value &call) {
    if (!call.isObject()) throw std::runtime_error("chat: a tool call must be an object");
    const Value &fn = call.find("function") ? call["function"] : call;
    if (!fn.isObject() || !fn.find("name") || !fn["name"].isString())
        throw std::runtime_error("chat: a tool call needs a function name");
    ToolCall out;
    out.name = fn["name"].asString();
    if (const Value *id = call.find("id"); id && id->isString()) out.id = id->asString();
    const Value *args = fn.find("arguments");
    if (args && args->isObject()) out.arguments = *args;
    else if (args && args->isString()) {
        // OpenAI sends the arguments as JSON text; HF's template wants them parsed
        const std::string text = trim(args->asString());
        if (text != "" && text != "{}" && text != "null") {
            try {
                out.arguments = json::parse(text);
            } catch (const json::Error &) {
            }
            if (!out.arguments.isObject())
                throw std::runtime_error("chat: tool call arguments must be a JSON object (" + out.name + ")");
        }
    }
    return out;
}

} // namespace

std::vector<ChatMessage> chatMessagesFromJson(const Value &messages) {
    std::vector<ChatMessage> out;
    for (const Value &m : messages.asArray()) {
        ChatMessage msg;
        msg.role = m["role"].asString();
        const Value *content = m.find("content");
        msg.fromJson = true;
        if (content) msg.contentJson = *content;
        for (const char *key : {"thinking", "reasoning", "reasoning_content"}) // as HF hands them to the template
            if (const Value *r = m.find(key)) {
                msg.reasoning = trim(r->isNull() ? "" : r->isString() ? r->asString() : renderReasoning(*r));
                break;
            }
        msg.contentIsString = !content || content->isString() || content->isNull();
        if (msg.role == "tool") {
            if (truthy(m.find("additional_tools"))) throw std::runtime_error("chat: additional_tools is not supported");
            if (const Value *id = m.find("tool_call_id"); id && !id->isNull())
                msg.toolCallId = id->isString() ? id->asString() : json::dumpsPython(*id);
            if (!content || content->isNull()) {
            } else if (content->isString()) {
                msg.content = content->asString();
                if (!msg.content.empty()) msg.toolParts = {msg.content};
            } else if (content->isArray()) {
                for (const Value &item : content->asArray()) msg.toolParts.push_back(toolPart(item));
            } else msg.toolParts = {toolPart(*content)};
        } else if (truthy(content)) msg.content = contentText(*content, msg.role);
        // the template takes the first of these that is defined, even if null
        for (const char *key : {"thinking", "reasoning", "reasoning_content"})
            if (const Value *t = m.find(key)) {
                msg.thinking = t->isNull() ? "" : t->asString();
                break;
            }
        if (const Value *calls = m.find("tool_calls"); calls && msg.role == "assistant" && !calls->isNull()) {
            if (!calls->isArray()) throw std::runtime_error("chat: tool_calls must be an array");
            for (const Value &call : calls->asArray()) msg.toolCalls.push_back(toolCallFromJson(call));
        }
        out.push_back(std::move(msg));
    }
    return out;
}

namespace {

std::string renderLfm3(const std::vector<ChatMessage> &all, const ChatOptions &options) {
    std::string out = kBos, system;
    size_t first = 0;
    if (!all.empty() && all[0].role == "system") {
        system = all[0].content;
        first = 1;
    }
    std::string tools;
    for (const Value &tool : options.tools) {
        const Value &fn = tool.isObject() && tool.find("function") ? tool["function"] : tool;
        if (!fn.isObject()) throw std::runtime_error("chat: a tool must be an object");
        if (truthy(fn.find("defer_loading")) || truthy(tool.find("defer_loading"))) continue;
        std::string line = "{";
        for (const auto &[key, value] : fn.asObject())
            if (key != "defer_loading") line += (line.size() > 1 ? ", " : "") + json::quote(key) + ": " + json::dumpsPython(value);
        tools += (tools.empty() ? "" : "\n") + line + "}";
    }
    if (!tools.empty()) system += (system.empty() ? "" : "\n\n") + std::string("<tools>\n") + tools + "\n</tools>";
    if (!system.empty()) out += "<|im_start|>system\n" + system + "<|im_end|>\n";

    size_t lastUser = SIZE_MAX; // none: every assistant turn is after it
    for (size_t i = first; i < all.size(); i++)
        if (all[i].role == "user") lastUser = i;

    std::vector<std::string> pending; // tool results merged into the next one's response
    for (size_t i = first; i < all.size(); i++) {
        const ChatMessage &m = all[i];
        if (m.role == "tool") {
            const ChatMessage *next = i + 1 < all.size() ? &all[i + 1] : nullptr;
            if (next && next->role == "tool" && !m.toolCallId.empty() && next->toolCallId == m.toolCallId) {
                pending.insert(pending.end(), m.toolParts.begin(), m.toolParts.end());
                continue;
            }
            out += "<|im_start|>tool\n";
            if (!pending.empty()) {
                pending.insert(pending.end(), m.toolParts.begin(), m.toolParts.end());
                out += toolResponse(pending);
                pending.clear();
            } else if (!m.contentIsString) out += toolResponse(m.toolParts);
            else if (m.content.find("<tool_response>") != std::string::npos) out += m.content;
            else out += toolResponse({m.content});
            out += "<|im_end|>\n";
            continue;
        }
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
        const bool continueTag = content.ends_with(kContinueTag);
        if (continueTag) content.resize(content.size() - kContinueTag.size());
        out += content + renderToolCalls(m.toolCalls) + (continueTag ? kContinueTag : "") + "<|im_end|>\n";
    }
    if (options.addGenerationPrompt)
        out += options.enableThinking ? "<|im_start|>assistant\n<think>" : "<|im_start|>assistant\n<think></think>";
    return out;
}

// ---- Qwen4 ----

// The template's render_content
std::string qwen4Content(const ChatMessage &m) {
    if (!m.contentJson) return m.content;
    const Value &c = *m.contentJson;
    if (c.isString()) return c.asString();
    if (c.isNull()) return "";
    if (!c.isArray()) return json::dumpsPython(c);
    std::string out;
    for (const Value &item : c.asArray()) {
        if (item.isString()) out += item.asString();
        else if (item.isObject() && typeOf(item) == "text") {
            const Value *text = item.find("text");
            if (truthy(text)) out += text->isString() ? text->asString() : json::dumpsPython(*text);
        } else if (item.isObject() && (typeOf(item) == "image" || typeOf(item) == "image_url" || typeOf(item) == "video" ||
                       typeOf(item) == "video_url" || typeOf(item) == "audio" || typeOf(item) == "audio_url"))
            throw std::runtime_error("chat: only text content is supported (" + m.role + " message)");
        else throw std::runtime_error("chat: unexpected content part type " + (item.isObject() && item.find("type") ? json::dumpsPython(item["type"]) : std::string("None")));
    }
    return out;
}

std::string qwen4ToolsBlock(const std::vector<Value> &tools) {
    std::string out = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
    for (const Value &tool : tools) {
        if (!tool.isObject()) throw std::runtime_error("chat: a tool must be an object");
        const Value *fn = tool.find("function");
        if (typeOf(tool) == "function" && fn) out += json::dumpsPython(tool);
        else if (fn) out += json::dumpsPython(Value::object({{"type", Value::string("function")}, {"function", *fn}}));
        else out += json::dumpsPython(Value::object({{"type", Value::string("function")}, {"function", tool}}));
        out += "\n";
    }
    return out + "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>";
}

// The template's reordering of tool results: a run of tool messages is sorted by the position of the call each answers
// (in the last assistant turn), unless one has content other than text or an id that is not one of the calls.
std::vector<const ChatMessage *> qwen4Order(const std::vector<ChatMessage> &all) {
    std::vector<const ChatMessage *> out;
    std::vector<std::pair<size_t, const ChatMessage *>> pending;
    std::vector<std::string> callIds;
    bool unresolved = false;
    const auto flush = [&] {
        if (!unresolved) std::stable_sort(pending.begin(), pending.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
        for (const auto &p : pending) out.push_back(p.second);
        pending.clear();
        unresolved = false;
    };
    for (const ChatMessage &m : all) {
        if (m.role != "tool") {
            flush();
            if (m.role == "assistant") {
                callIds.clear();
                for (const ToolCall &call : m.toolCalls)
                    if (!call.id.empty()) callIds.push_back(call.id);
            }
            out.push_back(&m);
            continue;
        }
        if (m.contentJson) {
            const Value &c = *m.contentJson;
            if (c.isArray()) {
                for (const Value &part : c.asArray())
                    if (!part.isString() && !(part.isObject() && typeOf(part) == "text")) unresolved = true;
            } else if (!c.isNull() && !c.isString()) unresolved = true;
        }
        size_t position = SIZE_MAX;
        for (size_t i = 0; i < callIds.size() && !m.toolCallId.empty(); i++)
            if (callIds[i] == m.toolCallId) {
                position = i;
                break;
            }
        if (position == SIZE_MAX) unresolved = true;
        pending.push_back({position, &m});
    }
    flush();
    return out;
}

std::string renderQwen4(const std::vector<ChatMessage> &input, const ChatOptions &options) {
    const std::string &requested = options.reasoningEffort;
    if (!requested.empty() && requested != "xhigh" && requested != "high" && requested != "low" && requested != "off")
        throw std::runtime_error("chat: unexpected reasoning effort " + requested);
    std::string effort;
    if (options.enableThinking) {
        if (requested == "off") throw std::runtime_error("chat: conflicting thinking settings: thinking on with reasoning effort off");
        effort = requested.empty() ? "high" : requested;
    } else {
        if (!requested.empty() && requested != "off") throw std::runtime_error("chat: conflicting thinking settings: thinking off with reasoning effort " + requested);
        effort = "off";
    }
    std::string out = "<|im_start|>system\nReasoning effort is set to " + effort + ".";
    if (!options.tools.empty()) out += "\n\n" + qwen4ToolsBlock(options.tools);
    out += "<|im_end|>\n";

    const std::vector<const ChatMessage *> messages = qwen4Order(input);
    size_t lastUser = 0;
    bool anyUser = false;
    if (!options.preserveThinking)
        for (size_t i = 0; i < messages.size(); i++)
            if (messages[i]->role == "user") lastUser = i, anyUser = true;
    for (size_t i = 0; i < messages.size(); i++) {
        const ChatMessage &m = *messages[i];
        const std::string role = m.role == "developer" ? "system" : m.role;
        if (role == "system" || role == "user") out += "<|im_start|>" + role + "\n" + qwen4Content(m) + "<|im_end|>\n";
        else if (role == "assistant") {
            std::string reasoning;
            if (!options.preserveThinking && anyUser && i < lastUser) reasoning = "";
            else if (m.fromJson) reasoning = m.reasoning.value_or("");
            else if (m.thinking) reasoning = trim(*m.thinking);
            out += "<|im_start|>assistant\n<think>";
            if (effort == "off" && reasoning.empty()) out += "</think>";
            else out += reasoning + "</think>";
            out += trim(qwen4Content(m));
            for (const ToolCall &call : m.toolCalls) {
                out += "<tool_call>\n<function=" + call.name + ">\n";
                if (call.arguments.isObject())
                    for (const auto &[key, value] : call.arguments.asObject()) out += "<parameter=" + key + ">\n" + renderValue(value) + "\n</parameter>\n";
                out += "</function>\n</tool_call>";
            }
            out += "<|im_end|>\n";
        } else if (role == "tool") out += "<|im_start|>tool\n" + qwen4Content(m) + "\n<|im_end|>\n";
        else throw std::runtime_error("chat: unexpected message role " + m.role);
    }
    if (options.addGenerationPrompt) out += std::string("<|im_start|>assistant\n<think>") + (effort == "off" ? "</think>" : "");
    return out;
}

} // namespace

std::string renderChat(const std::vector<ChatMessage> &messages, const ChatOptions &options) {
    return options.format == ChatFormat::Qwen4 ? renderQwen4(messages, options) : renderLfm3(messages, options);
}

// ---- replies ----

namespace {

// Python's int(text): optional sign, digits with single underscores between them; the digits normalised
std::optional<std::string> pythonInt(std::string_view text) {
    const std::string s = trim(text);
    size_t i = 0;
    bool negative = false;
    if (i < s.size() && (s[i] == '+' || s[i] == '-')) negative = s[i++] == '-';
    std::string digits;
    for (; i < s.size(); i++) {
        if (s[i] >= '0' && s[i] <= '9') digits += s[i];
        else if (s[i] == '_' && !digits.empty() && i + 1 < s.size() && s[i + 1] >= '0' && s[i + 1] <= '9') continue;
        else return std::nullopt;
    }
    if (digits.empty()) return std::nullopt;
    const size_t nonzero = digits.find_first_not_of('0');
    digits = nonzero == std::string::npos ? "0" : digits.substr(nonzero);
    return (negative && digits != "0" ? "-" : "") + digits;
}

// Python's float(text): decimal with optional fraction and exponent (underscores between digits), inf, nan
std::optional<double> pythonFloat(std::string_view text) {
    const std::string s = trim(text);
    size_t i = 0;
    std::string clean;
    if (i < s.size() && (s[i] == '+' || s[i] == '-')) clean += s[i++];
    std::string word;
    for (size_t j = i; j < s.size(); j++) word += char(std::tolower(static_cast<unsigned char>(s[j])));
    if (word == "inf" || word == "infinity") return clean == "-" ? -INFINITY : INFINITY;
    if (word == "nan") return NAN;
    const auto digits = [&](bool required) {
        size_t n = 0;
        for (; i < s.size(); i++) {
            if (s[i] >= '0' && s[i] <= '9') clean += s[i], n++;
            else if (s[i] == '_' && n > 0 && i + 1 < s.size() && s[i + 1] >= '0' && s[i + 1] <= '9') continue;
            else break;
        }
        return n > 0 || !required;
    };
    size_t mantissa = clean.size();
    digits(false);
    mantissa = clean.size() - mantissa;
    if (i < s.size() && s[i] == '.') {
        clean += s[i++];
        const size_t before = clean.size();
        digits(false);
        mantissa += clean.size() - before;
    }
    if (mantissa == 0) return std::nullopt;
    if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
        clean += s[i++];
        if (i < s.size() && (s[i] == '+' || s[i] == '-')) clean += s[i++];
        if (!digits(true)) return std::nullopt;
    }
    if (i != s.size()) return std::nullopt;
    return std::strtod(clean.c_str(), nullptr);
}

Value wholeNumber(double d) { // Python's int(d) for a whole float
    char buf[400];
    std::snprintf(buf, sizeof buf, "%.0f", d);
    return Value::integer(std::string(buf));
}

// The JSON schema types a parameter allows, as HF's _schema_types reads them
void schemaTypes(const Value &schema, std::vector<std::string> &types) {
    if (!schema.isObject()) return;
    if (const Value *t = schema.find("type")) {
        if (t->isString()) types.push_back(t->asString());
        else if (t->isArray())
            for (const Value &e : t->asArray())
                if (e.isString()) types.push_back(e.asString());
    }
    for (const char *key : {"anyOf", "oneOf"})
        if (const Value *choices = schema.find(key); choices && choices->isArray())
            for (const Value &c : choices->asArray()) schemaTypes(c, types);
    if (truthy(schema.find("nullable")) && std::find(types.begin(), types.end(), "null") == types.end())
        types.push_back("null");
}

// HF's _coerce: the first type the text reads as, else the text
Value coerce(const std::string &raw, const std::vector<std::string> &types) {
    for (const std::string &type : types) {
        if (type == "integer") {
            if (auto n = pythonInt(raw)) return Value::integer(*n);
            if (auto d = pythonFloat(raw); d && std::isfinite(*d) && *d == std::floor(*d)) return wholeNumber(*d);
        } else if (type == "number") {
            const auto d = pythonFloat(raw);
            if (!d || !std::isfinite(*d)) continue;
            return *d == std::floor(*d) && raw.find('.') == std::string::npos ? wholeNumber(*d) : Value::number(*d);
        } else if (type == "boolean") {
            std::string s = trim(raw);
            for (char &c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
            if (s == "true" || s == "1") return Value::boolean(true);
            if (s == "false" || s == "0") return Value::boolean(false);
        } else if (type == "null") {
            const std::string s = trim(raw);
            if (s == "null" || s == "None") return Value();
        } else if (type == "object" || type == "array") {
            try {
                Value v = json::parse(raw);
                if (type == "object" ? v.isObject() : v.isArray()) return v;
            } catch (const json::Error &) {
            }
        }
    }
    return Value::string(raw);
}

// A tool's parameter schemas by name (nullptr: no such tool or no properties)
const Value *toolProperties(const std::vector<Value> &tools, const std::string &name) {
    const Value *found = nullptr;
    for (const Value &tool : tools) {
        if (!tool.isObject()) continue;
        const Value &fn = tool.find("function") ? tool["function"] : tool;
        if (!fn.isObject() || !fn.find("name") || !fn["name"].isString() || fn["name"].asString() != name) continue;
        const Value *params = fn.find("parameters");
        const Value *props = params && params->isObject() ? params->find("properties") : nullptr;
        found = props && props->isObject() ? props : nullptr; // the last tool of that name wins, as in HF's dict
    }
    return found && found->size() > 0 ? found : nullptr;
}

// After "</parameter>": whitespace, then another parameter, "</function>" and whitespace to the end, or the end
bool parameterEnds(std::string_view body, size_t at) {
    at = skipSpace(body, at);
    if (at == body.size() || startsWith(body, at, "<parameter=")) return true;
    return startsWith(body, at, "</function>") && skipSpace(body, at + 11) == body.size();
}

// A tool call region's body: the parameters, as the response template's xml-inline tag_pattern finds them
Value parseParameters(std::string_view body) {
    Value::Object args;
    size_t pos = 0;
    while ((pos = body.find("<parameter=", pos)) != std::string_view::npos) {
        size_t k = pos + 11;
        while (k < body.size() && body[k] != '>' && body[k] != '\n') k++;
        if (k == pos + 11 || k >= body.size() || body[k] != '>') {
            pos++;
            continue;
        }
        const std::string key(body.substr(pos + 11, k - pos - 11));
        size_t start = k + 1;
        if (start < body.size() && body[start] == '\n') start++;
        // the shortest value followed by "\n?</parameter>" and a valid continuation
        size_t end = std::string_view::npos, after = 0;
        for (size_t j = start; j <= body.size() && end == std::string_view::npos; j++) {
            if (j < body.size() && body[j] == '\n' && startsWith(body, j + 1, "</parameter>") && parameterEnds(body, j + 13))
                end = j, after = j + 13;
            else if (startsWith(body, j, "</parameter>") && parameterEnds(body, j + 12))
                end = j, after = j + 12;
        }
        if (end == std::string_view::npos) {
            // the optional "\n" after the key may belong to the value instead; the regex would backtrack
            if (start == k + 2) {
                start = k + 1;
                for (size_t j = start; j <= body.size() && end == std::string_view::npos; j++)
                    if (startsWith(body, j, "</parameter>") && parameterEnds(body, j + 12)) end = j, after = j + 12;
            }
            if (end == std::string_view::npos) {
                pos++;
                continue;
            }
        }
        const std::string value(body.substr(start, end - start));
        bool replaced = false;
        for (auto &[existing, v] : args)
            if (existing == key) v = Value::string(value), replaced = true;
        if (!replaced) args.emplace_back(key, Value::string(value));
        pos = after;
    }
    return Value::object(std::move(args));
}

// "<tool_call>\s*<function=NAME>" at `at`: the end of the match and the name
std::optional<std::pair<size_t, std::string>> toolCallOpen(std::string_view text, size_t at) {
    if (!startsWith(text, at, "<tool_call>")) return std::nullopt;
    size_t i = skipSpace(text, at + 11);
    if (!startsWith(text, i, "<function=")) return std::nullopt;
    i += 10;
    const size_t nameStart = i;
    while (i < text.size() && text[i] != '\n' && text[i] != '>') i++;
    if (i == nameStart || i >= text.size() || text[i] != '>') return std::nullopt;
    return std::make_pair(i + 1, std::string(text.substr(nameStart, i - nameStart)));
}

ToolCall makeCall(const std::string &name, std::string_view body, const std::vector<Value> &tools) {
    ToolCall call;
    call.name = name;
    call.arguments = parseParameters(body);
    if (const Value *props = toolProperties(tools, name)) {
        Value::Object args = call.arguments.asObject();
        for (auto &[key, value] : args) {
            const Value *schema = props->find(key);
            std::vector<std::string> types;
            if (schema) schemaTypes(*schema, types);
            if (!types.empty()) value = coerce(value.asString(), types);
        }
        call.arguments = Value::object(std::move(args));
    }
    return call;
}

} // namespace

AssistantReply parseAssistantReply(std::string_view text, const std::vector<Value> &tools) {
    AssistantReply r;
    size_t pos = 0;
    std::string content;
    bool contentOpen = false;
    const auto closeContent = [&] {
        if (contentOpen) r.content = trim(content);
        content.clear();
        contentOpen = false;
    };
    const auto addContent = [&](std::string_view piece) {
        if (piece.empty()) return;
        content += piece;
        contentOpen = true;
    };
    while (pos < text.size()) {
        // the earliest region opening, or the end of the turn
        size_t at = pos;
        enum { None, Think, Call, End } kind = None;
        std::optional<std::pair<size_t, std::string>> open;
        for (; at < text.size(); at++) {
            if (text[at] != '<') continue;
            if (startsWith(text, at, "<think>")) kind = Think;
            else if ((open = toolCallOpen(text, at))) kind = Call;
            else if (startsWith(text, at, "<|im_end|>")) kind = End;
            if (kind != None) break;
        }
        addContent(text.substr(pos, at - pos));
        if (kind == None) break;
        closeContent();
        if (kind == End) {
            pos = skipSpace(text, at + 10);
            continue;
        }
        const size_t bodyStart = kind == Think ? at + 7 + (startsWith(text, at + 7, "\n") ? 1 : 0) : open->first;
        const std::string_view close = kind == Think ? "</think>" : "</tool_call>";
        size_t bodyEnd = text.find(close, bodyStart);
        if (bodyEnd == std::string_view::npos) bodyEnd = text.size(), pos = text.size();
        else pos = skipSpace(text, bodyEnd + close.size());
        const std::string_view body = text.substr(bodyStart, bodyEnd - bodyStart);
        if (kind == Think) r.thinking = trim(body);
        else r.toolCalls.push_back(makeCall(open->second, body, tools));
    }
    closeContent();
    if (r.thinking && r.thinking->empty()) r.thinking.reset();
    return r;
}

void ToolCallStream::call(std::vector<Event> &events, std::string_view text) {
    AssistantReply r = parseAssistantReply(text, tools_);
    if (r.toolCalls.empty()) {
        events.push_back({std::string(text), std::nullopt}); // not a well-formed call: text after all
        return;
    }
    for (ToolCall &c : r.toolCalls) {
        calls_++;
        events.push_back({"", std::move(c)});
    }
}

std::vector<ToolCallStream::Event> ToolCallStream::feed(std::string_view text) {
    static constexpr std::string_view kOpen = "<tool_call>", kClose = "</tool_call>";
    std::vector<Event> events;
    buffer_ += text;
    for (;;) {
        if (inCall_) {
            const size_t end = buffer_.find(kClose);
            if (end == std::string::npos) break;
            call(events, std::string_view(buffer_).substr(0, end + kClose.size()));
            buffer_.erase(0, end + kClose.size());
            inCall_ = false, afterCall_ = true;
            continue;
        }
        if (afterCall_) { // the response template drops the whitespace after a call
            buffer_.erase(0, skipSpace(buffer_, 0));
            if (buffer_.empty()) break;
            afterCall_ = false;
        }
        const size_t open = buffer_.find(kOpen);
        size_t emit = open;
        if (open == std::string::npos) {
            // hold back an ending that could be the start of "<tool_call>"
            emit = buffer_.size();
            for (size_t n = std::min(buffer_.size(), kOpen.size() - 1); n > 0; n--)
                if (std::string_view(buffer_).substr(buffer_.size() - n) == kOpen.substr(0, n)) {
                    emit = buffer_.size() - n;
                    break;
                }
        }
        if (emit > 0) events.push_back({buffer_.substr(0, emit), std::nullopt});
        buffer_.erase(0, emit);
        if (open == std::string::npos) break;
        inCall_ = true;
    }
    return events;
}

std::vector<ToolCallStream::Event> ToolCallStream::finish() {
    std::vector<Event> events;
    if (inCall_) call(events, buffer_);
    else if (!buffer_.empty() && !afterCall_) events.push_back({buffer_, std::nullopt});
    buffer_.clear();
    inCall_ = false;
    return events;
}

bool isKnownChatTemplate(std::string_view chatTemplate) {
    uint64_t h = 0xcbf29ce484222325ull; // FNV-1a
    for (unsigned char c : chatTemplate) h = (h ^ c) * 0x100000001b3ull;
    return h == 0x57456102e323105eull    // LFM3-1.7B's chat_template.jinja (12129 bytes)
        || h == 0x32c55d191c2e0f3ull; // Qwen4's, in tokenizer-compat/ (11897 bytes)
}

} // namespace pi
