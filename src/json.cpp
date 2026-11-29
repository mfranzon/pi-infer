#include "json.hpp"

#include <cmath>
#include <cstdlib>

namespace pi::json {

Value Value::boolean(bool b) {
    Value v;
    v.type_ = Type::Bool;
    v.bool_ = b;
    return v;
}

Value Value::number(double n) {
    Value v;
    v.type_ = Type::Number;
    v.number_ = n;
    return v;
}

Value Value::string(std::string s) {
    Value v;
    v.type_ = Type::String;
    v.string_ = std::move(s);
    return v;
}

Value Value::array(Array a) {
    Value v;
    v.type_ = Type::Array;
    v.array_ = std::move(a);
    return v;
}

Value Value::object(Object o) {
    Value v;
    v.type_ = Type::Object;
    v.object_ = std::move(o);
    return v;
}

static const char *typeName(Value::Type t) {
    switch (t) {
    case Value::Type::Null: return "null";
    case Value::Type::Bool: return "bool";
    case Value::Type::Number: return "number";
    case Value::Type::String: return "string";
    case Value::Type::Array: return "array";
    case Value::Type::Object: return "object";
    }
    return "?";
}

static void requireType(Value::Type actual, Value::Type expected) {
    if (actual != expected)
        throw Error(std::string("json: expected ") + typeName(expected) + ", got " + typeName(actual));
}

bool Value::asBool() const {
    requireType(type_, Type::Bool);
    return bool_;
}

double Value::asNumber() const {
    requireType(type_, Type::Number);
    return number_;
}

int64_t Value::asInt() const {
    requireType(type_, Type::Number);
    if (number_ != std::floor(number_) || std::fabs(number_) > 9007199254740992.0)
        throw Error("json: not an integer: " + std::to_string(number_));
    return static_cast<int64_t>(number_);
}

const std::string &Value::asString() const {
    requireType(type_, Type::String);
    return string_;
}

const Value::Array &Value::asArray() const {
    requireType(type_, Type::Array);
    return array_;
}

const Value::Object &Value::asObject() const {
    requireType(type_, Type::Object);
    return object_;
}

const Value *Value::find(std::string_view key) const {
    for (const auto &[k, v] : asObject())
        if (k == key) return &v;
    return nullptr;
}

const Value &Value::operator[](std::string_view key) const {
    const Value *v = find(key);
    if (!v) throw Error("json: missing key \"" + std::string(key) + "\"");
    return *v;
}

const Value &Value::operator[](size_t index) const {
    const Array &a = asArray();
    if (index >= a.size()) throw Error("json: index " + std::to_string(index) + " out of range");
    return a[index];
}

size_t Value::size() const {
    if (type_ == Type::Array) return array_.size();
    if (type_ == Type::Object) return object_.size();
    throw Error(std::string("json: size() of ") + typeName(type_));
}

namespace {

constexpr int kMaxDepth = 512;

class Parser {
public:
    explicit Parser(std::string_view text) : text_(text) {}

    Value document() {
        skipSpace();
        Value v = value(0);
        skipSpace();
        if (pos_ != text_.size()) fail("trailing characters");
        return v;
    }

private:
    std::string_view text_;
    size_t pos_ = 0;

    [[noreturn]] void fail(const char *message) const {
        throw Error(std::string("json: ") + message + " at byte " + std::to_string(pos_));
    }

    void skipSpace() {
        while (pos_ < text_.size()) {
            const char c = text_[pos_];
            if (c != ' ' && c != '\t' && c != '\n' && c != '\r') break;
            pos_++;
        }
    }

    char peek() const {
        if (pos_ >= text_.size()) fail("unexpected end");
        return text_[pos_];
    }

    void expect(char c) {
        if (peek() != c) fail(c == ':' ? "expected ':'" : "unexpected character");
        pos_++;
    }

    bool literal(std::string_view word) {
        if (text_.substr(pos_, word.size()) != word) return false;
        pos_ += word.size();
        return true;
    }

    Value value(int depth) {
        if (depth > kMaxDepth) fail("nesting too deep");
        const char c = peek();
        if (c == '{') return object(depth);
        if (c == '[') return array(depth);
        if (c == '"') return Value::string(string());
        if (c == '-' || (c >= '0' && c <= '9')) return Value::number(number());
        if (literal("true")) return Value::boolean(true);
        if (literal("false")) return Value::boolean(false);
        if (literal("null")) return Value();
        fail("unexpected character");
    }

    Value object(int depth) {
        expect('{');
        Value::Object members;
        skipSpace();
        if (peek() == '}') {
            pos_++;
            return Value::object(std::move(members));
        }
        for (;;) {
            skipSpace();
            if (peek() != '"') fail("expected a key");
            std::string key = string();
            skipSpace();
            expect(':');
            skipSpace();
            members.emplace_back(std::move(key), value(depth + 1));
            skipSpace();
            const char c = peek();
            pos_++;
            if (c == '}') break;
            if (c != ',') fail("expected ',' or '}'");
        }
        return Value::object(std::move(members));
    }

    Value array(int depth) {
        expect('[');
        Value::Array items;
        skipSpace();
        if (peek() == ']') {
            pos_++;
            return Value::array(std::move(items));
        }
        for (;;) {
            skipSpace();
            items.push_back(value(depth + 1));
            skipSpace();
            const char c = peek();
            pos_++;
            if (c == ']') break;
            if (c != ',') fail("expected ',' or ']'");
        }
        return Value::array(std::move(items));
    }

    bool digit() const { return pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9'; }

    double number() {
        const size_t start = pos_;
        if (text_[pos_] == '-') pos_++;
        if (!digit()) fail("invalid number");
        if (text_[pos_] == '0') {
            pos_++;
            if (digit()) fail("leading zero");
        } else {
            while (digit()) pos_++;
        }
        if (pos_ < text_.size() && text_[pos_] == '.') {
            pos_++;
            if (!digit()) fail("invalid number");
            while (digit()) pos_++;
        }
        if (pos_ < text_.size() && (text_[pos_] == 'e' || text_[pos_] == 'E')) {
            pos_++;
            if (pos_ < text_.size() && (text_[pos_] == '+' || text_[pos_] == '-')) pos_++;
            if (!digit()) fail("invalid number");
            while (digit()) pos_++;
        }
        const std::string token(text_.substr(start, pos_ - start));
        return std::strtod(token.c_str(), nullptr);
    }

    uint32_t hex4() {
        if (text_.size() - pos_ < 4) fail("truncated \\u escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; i++) {
            const char c = text_[pos_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= uint32_t(c - '0');
            else if (c >= 'a' && c <= 'f') v |= uint32_t(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= uint32_t(c - 'A' + 10);
            else fail("invalid \\u escape");
        }
        return v;
    }

    static void appendUtf8(std::string &out, uint32_t cp) {
        if (cp < 0x80) {
            out += char(cp);
        } else if (cp < 0x800) {
            out += char(0xC0 | (cp >> 6));
            out += char(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            out += char(0xE0 | (cp >> 12));
            out += char(0x80 | ((cp >> 6) & 0x3F));
            out += char(0x80 | (cp & 0x3F));
        } else {
            out += char(0xF0 | (cp >> 18));
            out += char(0x80 | ((cp >> 12) & 0x3F));
            out += char(0x80 | ((cp >> 6) & 0x3F));
            out += char(0x80 | (cp & 0x3F));
        }
    }

    std::string string() {
        expect('"');
        std::string out;
        for (;;) {
            const size_t runStart = pos_;
            while (pos_ < text_.size()) {
                const unsigned char c = static_cast<unsigned char>(text_[pos_]);
                if (c == '"' || c == '\\' || c < 0x20) break;
                pos_++;
            }
            out.append(text_.substr(runStart, pos_ - runStart));
            const char c = peek();
            pos_++;
            if (c == '"') return out;
            if (c != '\\') {
                pos_--;
                fail("control character in string");
            }
            const char e = peek();
            pos_++;
            switch (e) {
            case '"': out += '"'; break;
            case '\\': out += '\\'; break;
            case '/': out += '/'; break;
            case 'b': out += '\b'; break;
            case 'f': out += '\f'; break;
            case 'n': out += '\n'; break;
            case 'r': out += '\r'; break;
            case 't': out += '\t'; break;
            case 'u': {
                uint32_t cp = hex4();
                if (cp >= 0xDC00 && cp <= 0xDFFF) fail("lone low surrogate");
                if (cp >= 0xD800 && cp <= 0xDBFF) {
                    if (!literal("\\u")) fail("lone high surrogate");
                    const uint32_t low = hex4();
                    if (low < 0xDC00 || low > 0xDFFF) fail("invalid low surrogate");
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
                }
                appendUtf8(out, cp);
                break;
            }
            default: fail("invalid escape");
            }
        }
    }
};

} // namespace

Value parse(std::string_view text) {
    return Parser(text).document();
}

} // namespace pi::json
