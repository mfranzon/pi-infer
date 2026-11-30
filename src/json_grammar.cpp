#include "json_grammar.hpp"

#include <algorithm>
#include <map>

namespace pi {

using json::Value;

int32_t JsonSchema::add(Node node) {
    nodes_.push_back(std::move(node));
    return int32_t(nodes_.size() - 1);
}

int32_t JsonSchema::literal(std::string text) {
    literals_.push_back(std::move(text));
    return int32_t(literals_.size() - 1);
}

struct SchemaCompiler {
    using Node = JsonSchema::Node;
    using Kind = JsonSchema::Kind;

    SchemaCompiler(JsonSchema &out, const Value *root) : out(out), root(root) {}

    JsonSchema &out;
    const Value *root;
    std::map<std::string, int32_t> refs; // JSON pointer -> its node, set before it is compiled (recursion)

    // The "any value" node (an object or array of any values, a string, a number, true / false / null);
    // returns the "any object" node.
    int32_t anyObject() {
        out.any_ = out.add({});
        const int32_t object = out.add({.kind = Kind::Object, .additional = out.any_});
        const int32_t array = out.add({.kind = Kind::Array, .children = {out.any_}});
        const int32_t string = out.add({.kind = Kind::String});
        const int32_t number = out.add({.kind = Kind::Number});
        const int32_t literals = out.add({.kind = Kind::Literals,
            .literals = {out.literal("true"), out.literal("false"), out.literal("null")}});
        out.nodes_[size_t(out.any_)].children = {object, array, string, number, literals};
        return object;
    }

    void warn(std::string what) {
        if (std::find(out.warnings_.begin(), out.warnings_.end(), what) == out.warnings_.end())
            out.warnings_.push_back(std::move(what));
    }

    int32_t compile(const Value &schema) { return out.add(node(schema)); }

    Node any() { return out.nodes_[size_t(out.any_)]; }

    Node node(const Value &s) {
        if (s.isBool()) {
            if (!s.asBool()) throw json::Error("schema: false matches nothing");
            return any();
        }
        if (!s.isObject()) throw json::Error("schema: a schema is an object or a boolean");
        for (const char *key : {"pattern", "patternProperties", "format", "minimum", "maximum", "exclusiveMinimum",
                 "exclusiveMaximum", "multipleOf", "uniqueItems", "prefixItems", "not", "if", "minProperties",
                 "maxProperties", "propertyNames", "dependentRequired", "dependentSchemas", "contains"})
            if (s.find(key)) warn(std::string(key) + " is not enforced");
        Node n = plain(s);
        if (const Value *v = s.find("nullable"); v && v->isBool() && v->asBool()) {
            const int32_t inner = out.add(std::move(n));
            n = {.kind = Kind::Union, .children = {inner, out.add({.kind = Kind::Literals, .literals = {out.literal("null")}})}};
        }
        return n;
    }

    Node plain(const Value &s) {
        if (const Value *ref = s.find("$ref")) return {.kind = Kind::Union, .children = {resolve(*ref)}};
        if (const Value *v = s.find("const")) return {.kind = Kind::Literals, .literals = {out.literal(json::serialize(*v))}};
        if (const Value *v = s.find("enum")) {
            if (!v->isArray() || v->asArray().empty()) throw json::Error("schema: enum must be a non-empty array");
            Node n{.kind = Kind::Literals};
            for (const Value &e : v->asArray()) n.literals.push_back(out.literal(json::serialize(e)));
            return n;
        }
        for (const char *key : {"anyOf", "oneOf"})
            if (const Value *v = s.find(key)) {
                if (!v->isArray() || v->asArray().empty()) throw json::Error(std::string("schema: ") + key + " must be a non-empty array");
                Node n{.kind = Kind::Union};
                for (const Value &alt : v->asArray()) n.children.push_back(compile(alt));
                return n;
            }
        if (const Value *v = s.find("allOf")) {
            if (!v->isArray() || v->asArray().empty()) throw json::Error("schema: allOf must be a non-empty array");
            if (v->size() == 1) return node((*v)[0]);
            warn("allOf of several schemas is not enforced");
            return any();
        }
        if (const Value *type = s.find("type")) {
            if (type->isString()) return typed(s, type->asString());
            if (!type->isArray() || type->asArray().empty()) throw json::Error("schema: type must be a string or a list");
            Node n{.kind = Kind::Union};
            for (const Value &t : type->asArray()) {
                if (!t.isString()) throw json::Error("schema: type must be a string or a list of strings");
                n.children.push_back(out.add(typed(s, t.asString())));
            }
            return n;
        }
        for (const char *key : {"properties", "required", "additionalProperties"})
            if (s.find(key)) return typed(s, "object");
        for (const char *key : {"items", "minItems", "maxItems"})
            if (s.find(key)) return typed(s, "array");
        for (const char *key : {"minLength", "maxLength"})
            if (s.find(key)) return typed(s, "string");
        return any();
    }

    static uint32_t count(const Value &s, const char *key, uint32_t fallback) {
        const Value *v = s.find(key);
        if (!v) return fallback;
        const int64_t n = v->asInt();
        if (n < 0) throw json::Error(std::string("schema: ") + key + " must be >= 0");
        return uint32_t(std::min<int64_t>(n, UINT32_MAX));
    }

    Node typed(const Value &s, const std::string &type) {
        if (type == "string") return {.kind = Kind::String, .min = count(s, "minLength", 0), .max = count(s, "maxLength", UINT32_MAX)};
        if (type == "number") return {.kind = Kind::Number};
        if (type == "integer") return {.kind = Kind::Integer};
        if (type == "boolean") return {.kind = Kind::Literals, .literals = {out.literal("true"), out.literal("false")}};
        if (type == "null") return {.kind = Kind::Literals, .literals = {out.literal("null")}};
        if (type == "array") {
            const Value *items = s.find("items");
            Node n{.kind = Kind::Array, .children = {items ? compile(*items) : out.any_},
                .min = count(s, "minItems", 0), .max = count(s, "maxItems", UINT32_MAX)};
            if (n.min > n.max) throw json::Error("schema: minItems > maxItems");
            return n;
        }
        if (type != "object") throw json::Error("schema: unknown type " + type);
        Node n{.kind = Kind::Object};
        const Value *properties = s.find("properties");
        if (properties) {
            if (!properties->isObject()) throw json::Error("schema: properties must be an object");
            if (properties->size() > 64) throw json::Error("schema: more than 64 properties in an object");
            for (const auto &[name, sub] : properties->asObject()) {
                n.literals.push_back(out.literal(json::quote(name)));
                n.children.push_back(compile(sub));
            }
        }
        if (const Value *required = s.find("required")) {
            if (!required->isArray()) throw json::Error("schema: required must be an array");
            for (const Value &r : required->asArray()) {
                bool known = false;
                for (size_t i = 0; properties && i < properties->asObject().size(); i++)
                    if (properties->asObject()[i].first == r.asString()) n.required |= uint64_t(1) << i, known = true;
                if (!known) warn("required " + r.asString() + " is not in properties");
            }
        }
        const Value *more = s.find("additionalProperties");
        if (!more) n.additional = n.children.empty() ? out.any_ : -1;
        else if (more->isBool()) n.additional = more->asBool() ? out.any_ : -1;
        else n.additional = compile(*more);
        return n;
    }

    int32_t resolve(const Value &ref) {
        if (!ref.isString()) throw json::Error("schema: $ref must be a string");
        const std::string &r = ref.asString();
        if (auto it = refs.find(r); it != refs.end()) return it->second;
        const Value *target = nullptr;
        if (r.starts_with("#")) {
            target = root;
            std::string_view rest = std::string_view(r).substr(1);
            while (target && !rest.empty()) {
                if (rest[0] != '/') {
                    target = nullptr;
                    break;
                }
                rest.remove_prefix(1);
                const size_t slash = std::min(rest.find('/'), rest.size());
                std::string token;
                for (size_t i = 0; i < slash; i++) {
                    if (rest[i] == '~' && i + 1 < slash && (rest[i + 1] == '0' || rest[i + 1] == '1')) token += rest[++i] == '0' ? '~' : '/';
                    else token += rest[i];
                }
                rest.remove_prefix(slash);
                if (target->isObject()) target = target->find(token);
                else if (target->isArray() && !token.empty() && token.find_first_not_of("0123456789") == std::string::npos &&
                         std::stoull(token) < target->size())
                    target = &(*target)[std::stoull(token)];
                else target = nullptr;
            }
        }
        const int32_t index = out.add({});
        refs[r] = index;
        if (!target) warn("$ref " + r + " is not found (any value)");
        out.nodes_[size_t(index)] = target ? node(*target) : any();
        return index;
    }
};

JsonSchema JsonSchema::anyObject() {
    JsonSchema s;
    s.root_ = SchemaCompiler(s, nullptr).anyObject();
    return s;
}

JsonSchema JsonSchema::compile(const json::Value &schema) {
    JsonSchema s;
    SchemaCompiler c(s, &schema);
    c.anyObject();
    s.root_ = c.compile(schema);
    return s;
}

// ---------------------------------------------------------------------------------------------------------

namespace {

enum FrameKind : uint8_t { kValue, kObject, kArray, kString, kNumber, kLiteral };
enum ObjectPhase : uint8_t { kObjectOpen, kObjectColon, kObjectNext, kObjectKey };
enum ArrayPhase : uint8_t { kArrayOpen, kArrayNext, kArrayItem };
enum StringPhase : uint8_t { kChars, kEscape, kHex1, kHex4 = kHex1 + 3 };

bool isSpace(unsigned char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }
bool isDigit(unsigned char c) { return c >= '0' && c <= '9'; }
bool isHex(unsigned char c) { return isDigit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'); }

constexpr size_t kMaxStacks = 64;

} // namespace

JsonMatcher::JsonMatcher(const JsonSchema &schema) : schema_(&schema) {
    stacks_.push_back({Frame{.kind = kValue, .node = schema.root_}});
}

bool JsonMatcher::numberFinal(const Frame &f) { return f.phase == 2 || f.phase == 3 || f.phase == 5 || f.phase == 8; }

bool JsonMatcher::complete() const {
    for (const Stack &s : stacks_)
        if (s.empty() || (s.size() == 1 && s[0].kind == kNumber && numberFinal(s[0]))) return true;
    return false;
}

bool JsonMatcher::finished() const {
    return std::all_of(stacks_.begin(), stacks_.end(), [](const Stack &s) { return s.empty(); });
}

bool JsonMatcher::feed(std::string_view bytes) {
    std::vector<Stack> stacks = stacks_;
    for (char c : bytes)
        if (!step(stacks, static_cast<unsigned char>(c))) return false;
    stacks_ = std::move(stacks);
    return true;
}

bool JsonMatcher::accepts(std::string_view bytes) const {
    std::vector<Stack> stacks = stacks_;
    for (char c : bytes)
        if (!step(stacks, static_cast<unsigned char>(c))) return false;
    return true;
}

bool JsonMatcher::step(std::vector<Stack> &stacks, unsigned char c) const {
    std::vector<Stack> next;
    for (Stack &s : stacks) advance(std::move(s), c, next);
    // the same reading reached two ways is kept once
    size_t kept = 0;
    for (size_t i = 0; i < next.size() && kept < kMaxStacks; i++)
        if (std::find(next.begin(), next.begin() + ptrdiff_t(kept), next[i]) == next.begin() + ptrdiff_t(kept)) {
            if (i != kept) next[kept] = std::move(next[i]);
            kept++;
        }
    next.resize(kept);
    stacks = std::move(next);
    return !stacks.empty();
}

void JsonMatcher::startValue(Stack &&s, int32_t node, unsigned char c, std::vector<Stack> &out, int hops) const {
    const JsonSchema::Node &n = schema_->nodes_[size_t(node)];
    using Kind = JsonSchema::Kind;
    switch (n.kind) {
    case Kind::Union:
        if (hops > JsonSchema::kMaxDepth) return; // a cycle of references
        for (size_t i = 0; i < n.children.size(); i++) {
            Stack branch = i + 1 < n.children.size() ? s : std::move(s);
            startValue(std::move(branch), n.children[i], c, out, hops + 1);
        }
        return;
    case Kind::Literals:
        for (int32_t lit : n.literals) {
            const std::string &text = schema_->literals_[size_t(lit)];
            if (text.empty() || static_cast<unsigned char>(text[0]) != c) continue;
            Stack branch = s;
            if (text.size() > 1) branch.push_back(Frame{.kind = kLiteral, .node = lit, .count = 1});
            out.push_back(std::move(branch));
        }
        return;
    case Kind::String:
        if (c == '"') {
            s.push_back(Frame{.kind = kString, .node = node});
            out.push_back(std::move(s));
        }
        return;
    case Kind::Number:
    case Kind::Integer:
        if (c == '-' || isDigit(c)) {
            s.push_back(Frame{.kind = kNumber, .node = node});
            advance(std::move(s), c, out);
        }
        return;
    case Kind::Object:
    case Kind::Array:
        if (c != (n.kind == Kind::Object ? '{' : '[') || s.size() >= size_t(JsonSchema::kMaxDepth)) return;
        s.push_back(Frame{.kind = n.kind == Kind::Object ? kObject : kArray, .node = node});
        out.push_back(std::move(s));
        return;
    }
}

void JsonMatcher::startKey(Stack &&s, unsigned char c, std::vector<Stack> &out) const {
    if (c != '"') return;
    Frame &object = s.back();
    const JsonSchema::Node &n = schema_->nodes_[size_t(object.node)];
    object.phase = kObjectColon;
    for (size_t i = 0; i < n.children.size(); i++) {
        if (object.seen >> i & 1) continue;
        object.current = int32_t(i);
        Stack branch = s;
        branch.push_back(Frame{.kind = kLiteral, .node = n.literals[i], .count = 1});
        out.push_back(std::move(branch));
    }
    if (n.additional >= 0) {
        object.current = -1;
        s.push_back(Frame{.kind = kString, .node = -1});
        out.push_back(std::move(s));
    }
}

void JsonMatcher::advance(Stack &&s, unsigned char c, std::vector<Stack> &out) const {
    if (s.empty()) return; // a whole value: nothing may follow
    Frame &f = s.back();
    const JsonSchema::Node *n = f.node >= 0 && f.kind != kLiteral ? &schema_->nodes_[size_t(f.node)] : nullptr;
    const bool spaced = f.kind == kValue || f.kind == kObject || f.kind == kArray;
    if (spaced && isSpace(c)) {
        if (f.ws < JsonSchema::kMaxWhitespace) {
            f.ws++;
            out.push_back(std::move(s));
        }
        return;
    }
    if (spaced) f.ws = 0;

    switch (f.kind) {
    case kValue: {
        const int32_t node = f.node;
        s.pop_back();
        startValue(std::move(s), node, c, out);
        return;
    }
    case kObject: {
        const bool closes = (n->required & ~f.seen) == 0;
        bool moreKeys = n->additional >= 0;
        for (size_t i = 0; i < n->children.size(); i++) moreKeys |= !(f.seen >> i & 1);
        switch (f.phase) {
        case kObjectOpen:
            if (c == '}') {
                if (closes) s.pop_back(), out.push_back(std::move(s));
                return;
            }
            startKey(std::move(s), c, out);
            return;
        case kObjectKey:
            startKey(std::move(s), c, out);
            return;
        case kObjectColon: {
            if (c != ':') return;
            int32_t value = n->additional;
            if (f.current >= 0) value = n->children[size_t(f.current)], f.seen |= uint64_t(1) << f.current;
            f.phase = kObjectNext;
            s.push_back(Frame{.kind = kValue, .node = value});
            out.push_back(std::move(s));
            return;
        }
        case kObjectNext:
            if (c == ',' && moreKeys) f.phase = kObjectKey, out.push_back(std::move(s));
            else if (c == '}' && closes) s.pop_back(), out.push_back(std::move(s));
            return;
        }
        return;
    }
    case kArray:
        if (f.phase == kArrayNext) {
            if (c == ',' && f.count < n->max) f.phase = kArrayItem, out.push_back(std::move(s));
            else if (c == ']' && f.count >= n->min) s.pop_back(), out.push_back(std::move(s));
            return;
        }
        if (c == ']') {
            if (f.phase == kArrayOpen && n->min == 0) s.pop_back(), out.push_back(std::move(s));
            return;
        }
        if (f.count >= n->max) return;
        f.count++;
        f.phase = kArrayNext;
        startValue(std::move(s), n->children[0], c, out);
        return;
    case kString: {
        const uint32_t min = n ? n->min : 0, max = n ? n->max : UINT32_MAX;
        if (f.phase == kChars) {
            if (c == '"') {
                if (f.count >= min) s.pop_back(), out.push_back(std::move(s));
                return;
            }
            if (c < 0x20) return;
            if ((c & 0xC0) != 0x80) { // a character starts (or an escape)
                if (f.count >= max) return;
                f.count++;
            }
            if (c == '\\') f.phase = kEscape;
        } else if (f.phase == kEscape) {
            if (c == 'u') f.phase = kHex1;
            else if (std::string_view("\"\\/bfnrt").find(char(c)) != std::string_view::npos) f.phase = kChars;
            else return;
        } else {
            if (!isHex(c)) return;
            f.phase = f.phase == kHex4 ? kChars : f.phase + 1;
        }
        out.push_back(std::move(s));
        return;
    }
    case kNumber: {
        // 0 start, 1 after '-', 2 a leading 0, 3 integer digits, 4 after '.', 5 fraction digits,
        // 6 after 'e', 7 after the exponent's sign, 8 exponent digits
        const bool real = n->kind == JsonSchema::Kind::Number;
        const bool e = (c == 'e' || c == 'E') && real;
        int next = -1;
        switch (f.phase) {
        case 0: next = c == '-' ? 1 : c == '0' ? 2 : isDigit(c) ? 3 : -1; break;
        case 1: next = c == '0' ? 2 : isDigit(c) ? 3 : -1; break;
        case 2: next = c == '.' && real ? 4 : e ? 6 : -1; break;
        case 3: next = isDigit(c) ? 3 : c == '.' && real ? 4 : e ? 6 : -1; break;
        case 4: next = isDigit(c) ? 5 : -1; break;
        case 5: next = isDigit(c) ? 5 : e ? 6 : -1; break;
        case 6: next = c == '+' || c == '-' ? 7 : isDigit(c) ? 8 : -1; break;
        case 7:
        case 8: next = isDigit(c) ? 8 : -1; break;
        }
        if (next >= 0 && f.count < uint32_t(JsonSchema::kMaxNumber)) {
            f.phase = uint8_t(next);
            f.count++;
            out.push_back(std::move(s));
        } else if (numberFinal(f)) { // the number ended: the byte is its parent's
            s.pop_back();
            advance(std::move(s), c, out);
        }
        return;
    }
    case kLiteral: {
        const std::string &text = schema_->literals_[size_t(f.node)];
        if (f.count >= text.size() || static_cast<unsigned char>(text[f.count]) != c) return;
        if (++f.count == text.size()) s.pop_back();
        out.push_back(std::move(s));
        return;
    }
    }
}

} // namespace pi
