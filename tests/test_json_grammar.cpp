#include "json_grammar.hpp"
#include "test.hpp"

using namespace pi;

namespace {

// fed whole, and a whole value
bool matches(const JsonSchema &schema, std::string_view text) {
    JsonMatcher m(schema);
    return m.feed(text) && m.complete();
}

// fed byte by byte: the same as fed whole
bool prefix(const JsonSchema &schema, std::string_view text) {
    JsonMatcher m(schema);
    for (char c : text)
        if (!m.feed(std::string_view(&c, 1))) return false;
    return true;
}

JsonSchema schema(const char *text) { return JsonSchema::compile(json::parse(text)); }

} // namespace

TEST(json_grammar_any_object) {
    const JsonSchema s = JsonSchema::anyObject();
    CHECK(matches(s, "{}"));
    CHECK(matches(s, R"({"a": [1, -2.5e+3, true, null, {"b": "x\"\\\u00e9"}], "c": {}})"));
    CHECK(matches(s, "{\n  \"a\" : 0 ,\n  \"b\":\"é\"\n}"));
    CHECK(prefix(s, R"({"a": [1, -2.5e+3, true, null, {"b": "x\"\\\u00e9"}], "c": {}})"));
    CHECK(!matches(s, "[]"));
    CHECK(!matches(s, "\"x\""));
    CHECK(!matches(s, "{\"a\": 1"));    // not whole
    CHECK(!prefix(s, "{\"a\": 1}}"));  // nothing after the value
    CHECK(!prefix(s, "{\"a\": 1} "));
    CHECK(!prefix(s, "{a: 1}"));
    CHECK(!prefix(s, "{\"a\": 01}"));  // numbers as JSON writes them
    CHECK(!prefix(s, "{\"a\": 1.}"));
    CHECK(!prefix(s, "{\"a\": .5}"));
    CHECK(!prefix(s, "{\"a\": +1}"));
    CHECK(!prefix(s, "{\"a\": 1,}"));
    CHECK(!prefix(s, "{\"a\": [1,]}"));
    CHECK(!prefix(s, "{\"a\": tru}"));
    CHECK(!prefix(s, "{\"a\": \"\n\"}")); // control characters are escaped
    CHECK(!prefix(s, "{\"a\": \"\\x\"}"));
    CHECK(!prefix(s, "{\"a\": \"\\u12g4\"}"));
    CHECK(prefix(s, "{\"a\": \"\\u12aF\"}"));
    CHECK(!prefix(s, "```json"));

    JsonMatcher m(s);
    CHECK(!m.complete() && !m.finished());
    CHECK(m.accepts("{") && !m.accepts("}"));
    CHECK(!m.feed("{\"a\": x") && m.accepts("{")); // a refused feed changes nothing
    CHECK(m.feed("{\"a\": 1}") && m.complete() && m.finished());
}

TEST(json_grammar_whitespace_and_depth) {
    const JsonSchema s = JsonSchema::anyObject();
    const std::string spaces(JsonSchema::kMaxWhitespace, ' ');
    CHECK(matches(s, spaces + "{" + spaces + "}"));
    CHECK(!prefix(s, spaces + " {"));
    CHECK(!prefix(s, "{\"a\":" + spaces + "\n1}"));
    std::string deep = "{\"a\":";
    for (int i = 1; i < JsonSchema::kMaxDepth; i++) deep += "["; // kMaxDepth containers
    CHECK(prefix(s, deep));
    CHECK(!prefix(s, deep + "["));
    CHECK(prefix(s, "{\"a\": " + std::string(JsonSchema::kMaxNumber, '1')));
    CHECK(!prefix(s, "{\"a\": " + std::string(JsonSchema::kMaxNumber + 1, '1')));
}

TEST(json_grammar_objects) {
    const JsonSchema s = schema(R"({"type": "object", "properties": {"name": {"type": "string"},
        "age": {"type": "integer"}, "tags": {"type": "array", "items": {"type": "string"}}}, "required": ["name", "age"]})");
    CHECK(matches(s, R"({"name": "Ada", "age": 36})"));
    CHECK(matches(s, R"({"age": 36, "tags": ["x", "y"], "name": "Ada"})")); // any order
    CHECK(!prefix(s, R"({"name": "Ada"})"));            // age is required
    CHECK(!prefix(s, R"({"name": "Ada", "name": "B")")); // each once
    CHECK(!prefix(s, R"({"nick": "A")"));                // no other properties
    CHECK(!prefix(s, R"({"age": 36.5)"));
    CHECK(!prefix(s, R"({"age": 3e2)"));
    CHECK(!prefix(s, R"({"age": "36")"));
    CHECK(!prefix(s, R"({"tags": [1])"));
    CHECK(prefix(s, R"({"age": -0, "name": "")"));

    // a key can be the start of two properties' names
    const JsonSchema t = schema(R"({"properties": {"a": {"type": "number"}, "ab": {"type": "boolean"}}})");
    CHECK(matches(t, R"({"a": 1, "ab": true})"));
    CHECK(matches(t, "{}"));
    CHECK(!prefix(t, R"({"ab": 1)"));
    CHECK(!prefix(t, R"({"a": 1, "ab": true,)")); // nothing left to add

    // other properties when the schema says so
    const JsonSchema u = schema(R"({"properties": {"a": {"type": "number"}}, "additionalProperties": {"type": "string"}})");
    CHECK(matches(u, R"({"b": "x", "a": 1})"));
    CHECK(!prefix(u, R"({"b": 1)"));
    CHECK(matches(schema(R"({"type": "object"})"), R"({"x": [null]})"));
    CHECK(!prefix(schema(R"({"type": "object", "additionalProperties": false})"), R"({")"));
}

TEST(json_grammar_values) {
    CHECK(matches(schema(R"({"enum": ["red", "green", 3, null]})"), "\"green\""));
    CHECK(matches(schema(R"({"enum": ["red", "green", 3, null]})"), "3"));
    CHECK(!prefix(schema(R"({"enum": ["red", "green"]})"), "\"blue"));
    CHECK(matches(schema(R"({"const": {"a": [1, "x"]}})"), R"({"a":[1,"x"]})"));
    CHECK(matches(schema(R"({"type": ["string", "null"]})"), "null"));
    CHECK(matches(schema(R"({"type": "string", "nullable": true})"), "null"));
    CHECK(!prefix(schema(R"({"type": ["string", "null"]})"), "1"));
    CHECK(matches(schema(R"({"anyOf": [{"type": "integer"}, {"type": "array", "items": {"type": "boolean"}}]})"), "[true]"));
    CHECK(matches(schema(R"({"oneOf": [{"properties": {"a": {"const": 1}}, "required": ["a"]},
        {"properties": {"a": {"const": 2}, "b": {}}, "required": ["b"]}]})"), R"({"a": 2, "b": 0})"));
    CHECK(!prefix(schema(R"({"oneOf": [{"properties": {"a": {"const": 1}}, "required": ["a"]},
        {"properties": {"a": {"const": 2}, "b": {}}, "required": ["b"]}]})"), R"({"a": 2})"));
    CHECK(matches(schema("true"), "[1, {}]"));
    CHECK(matches(schema("{}"), "\"x\""));

    // a number at the top: whole but not finished, it can go on
    const JsonSchema number = schema(R"({"type": "number"})");
    JsonMatcher m(number);
    CHECK(m.feed("12") && m.complete() && !m.finished());
    CHECK(m.feed(".5") && m.complete());
    CHECK(m.feed("e") && !m.complete());

    // lengths
    const JsonSchema s = schema(R"({"type": "array", "items": {"type": "string", "minLength": 2, "maxLength": 3},
        "minItems": 1, "maxItems": 2})");
    CHECK(matches(s, R"(["ab", "é\nc"])"));
    CHECK(!prefix(s, "[]"));
    CHECK(!prefix(s, R"(["a")"));
    CHECK(!prefix(s, R"(["abcd")"));
    CHECK(!prefix(s, R"(["ab", "cd",)"));
}

TEST(json_grammar_refs) {
    const JsonSchema s = schema(R"({"$defs": {"node": {"type": "object", "properties": {"value": {"type": "integer"},
        "children": {"type": "array", "items": {"$ref": "#/$defs/node"}}}, "required": ["value"]}},
        "$ref": "#/$defs/node"})");
    CHECK(s.warnings().empty());
    CHECK(matches(s, R"({"value": 1, "children": [{"value": 2}, {"value": 3, "children": []}]})"));
    CHECK(!prefix(s, R"({"value": 1, "children": [{"children": []})"));

    // ~1 is "/", ~0 is "~"
    CHECK(matches(schema(R"({"definitions": {"a/b~": {"type": "boolean"}}, "items": {"$ref": "#/definitions/a~1b~0"}})"), "[true]"));
    // a cycle that reads nothing matches nothing, and stops
    CHECK(!prefix(schema(R"({"$defs": {"a": {"$ref": "#/$defs/a"}}, "$ref": "#/$defs/a"})"), "1"));

    const JsonSchema loose = schema(R"({"properties": {"a": {"$ref": "#/nowhere"}, "b": {"type": "string",
        "pattern": "^x"}}, "required": ["c"]})");
    CHECK(loose.warnings().size() == 3);
    CHECK(matches(loose, R"({"a": [1], "b": "y"})"));

    CHECK_THROWS(schema(R"({"type": "text"})"));
    CHECK_THROWS(schema("false"));
    CHECK_THROWS(schema("[]"));
    CHECK_THROWS(schema(R"({"enum": []})"));
}
