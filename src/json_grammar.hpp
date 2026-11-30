#pragma once

#include "json.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

// Constrained decoding for JSON replies: a JSON schema compiled into a matcher that reads a reply byte by
// byte and says which bytes may come next, so the sampler can draw only tokens that keep the reply valid.
//
// Enforced: type (one or a list), enum, const, properties, required, additionalProperties, items,
// minItems / maxItems, minLength / maxLength, anyOf / oneOf (oneOf as anyOf), allOf of one schema,
// nullable, local $ref ("#", "#/$defs/x", any JSON pointer into the schema), recursion included. Properties may
// come in any order, each at most once. An object with properties takes no others unless
// additionalProperties says so (JSON Schema's default would allow any: small models then add their own).
// Ignored (the reply is valid JSON of the right shape but may break them): pattern, format, minimum /
// maximum, multipleOf, uniqueItems, prefixItems, not, if / then / else, and allOf of several schemas
// (that node takes any value); warnings() lists what was ignored.
//
// Whitespace is allowed where JSON allows it, but at most kMaxWhitespace bytes in a row, and none after the
// value: a small model can otherwise loop on newlines. Numbers are at most kMaxNumber bytes. Values nest at most
// kMaxDepth deep. Strings are not checked for valid UTF-8; control characters must be escaped.
namespace pi {

class JsonSchema {
public:
    static constexpr int kMaxWhitespace = 48, kMaxNumber = 32, kMaxDepth = 32;

    static JsonSchema anyObject();                       // response_format json_object: any JSON object
    static JsonSchema compile(const json::Value &schema); // throws json::Error if it is not a schema

    const std::vector<std::string> &warnings() const { return warnings_; }

private:
    friend class JsonMatcher;
    friend struct SchemaCompiler;
    enum class Kind : uint8_t { Union, Literals, String, Number, Integer, Object, Array };
    struct Node {
        Kind kind = Kind::Union;
        std::vector<int32_t> children = {}; // Union: alternatives; Object: each property's value; Array: [items]
        std::vector<int32_t> literals = {}; // Literals: texts; Object: each property's quoted name
        uint64_t required = 0;          // Object: a bit per property
        int32_t additional = -1;        // Object: the value of other properties (-1: none allowed)
        uint32_t min = 0, max = UINT32_MAX; // Array: items, String: characters
    };
    int32_t add(Node node);
    int32_t literal(std::string text);

    std::vector<Node> nodes_;
    std::vector<std::string> literals_;
    int32_t root_ = 0, any_ = 0;
    std::vector<std::string> warnings_;
};

// Reads a reply against a schema, which must outlive it. Copies are independent.
class JsonMatcher {
public:
    explicit JsonMatcher(const JsonSchema &schema);

    bool feed(std::string_view bytes);           // false, with nothing consumed, if the bytes cannot follow
    bool accepts(std::string_view bytes) const;  // whether feed would succeed
    bool complete() const; // what was read is a whole value
    bool finished() const; // complete, and nothing more can follow (an object closed, not a number)

private:
    struct Frame {
        uint8_t kind, phase = 0, ws = 0;
        int32_t node;        // Literal: the text
        int32_t current = -1; // Object: the property being read (-1: another one)
        uint32_t count = 0;  // Array: items so far; String: characters; Number: bytes; Literal: bytes matched
        uint64_t seen = 0;   // Object: the properties so far
        bool operator==(const Frame &) const = default;
    };
    using Stack = std::vector<Frame>;

    bool step(std::vector<Stack> &stacks, unsigned char c) const;
    void advance(Stack &&s, unsigned char c, std::vector<Stack> &out) const;
    void startValue(Stack &&s, int32_t node, unsigned char c, std::vector<Stack> &out, int hops = 0) const;
    void startKey(Stack &&s, unsigned char c, std::vector<Stack> &out) const;
    static bool numberFinal(const Frame &f);

    const JsonSchema *schema_;
    std::vector<Stack> stacks_; // the ways the bytes so far can be read; empty stack: a whole value
};

} // namespace pi
