#include "json.hpp"

#include <charconv>
#include <cmath>
#include <cstdio>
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

Value Value::integer(int64_t n) { return integer(std::to_string(n)); }

Value Value::integer(std::string digits) {
    Value v = number(std::strtod(digits.c_str(), nullptr));
    v.integer_ = true;
    v.string_ = digits == "-0" ? "0" : std::move(digits); // Python's int("-0") is 0
    return v;
}

const std::string &Value::integerText() const {
    if (!isInteger()) throw Error("json: not an integer literal");
    return string_;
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
        if (c == '-' || (c >= '0' && c <= '9')) return number();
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

    Value number() {
        const size_t start = pos_;
        bool integer = true;
        if (text_[pos_] == '-') pos_++;
        if (!digit()) fail("invalid number");
        if (text_[pos_] == '0') {
            pos_++;
            if (digit()) fail("leading zero");
        } else {
            while (digit()) pos_++;
        }
        if (pos_ < text_.size() && text_[pos_] == '.') {
            integer = false;
            pos_++;
            if (!digit()) fail("invalid number");
            while (digit()) pos_++;
        }
        if (pos_ < text_.size() && (text_[pos_] == 'e' || text_[pos_] == 'E')) {
            integer = false;
            pos_++;
            if (pos_ < text_.size() && (text_[pos_] == '+' || text_[pos_] == '-')) pos_++;
            if (!digit()) fail("invalid number");
            while (digit()) pos_++;
        }
        std::string token(text_.substr(start, pos_ - start));
        if (integer) return Value::integer(std::move(token));
        return Value::number(std::strtod(token.c_str(), nullptr));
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

namespace pi::json {

namespace {

// Valid UTF-8 sequence length at s[i], or 0.
size_t utf8Length(std::string_view s, size_t i) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    size_t n;
    uint32_t cp;
    if (c < 0x80) return 1;
    if ((c & 0xE0) == 0xC0) n = 2, cp = c & 0x1F;
    else if ((c & 0xF0) == 0xE0) n = 3, cp = c & 0x0F;
    else if ((c & 0xF8) == 0xF0) n = 4, cp = c & 0x07;
    else return 0;
    if (i + n > s.size()) return 0;
    for (size_t k = 1; k < n; k++) {
        const unsigned char d = static_cast<unsigned char>(s[i + k]);
        if ((d & 0xC0) != 0x80) return 0;
        cp = (cp << 6) | (d & 0x3F);
    }
    const uint32_t min = n == 2 ? 0x80 : n == 3 ? 0x800 : 0x10000;
    if (cp < min || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) return 0;
    return n;
}

void write(const Value &v, std::string &out) {
    switch (v.type()) {
    case Value::Type::Null: out += "null"; break;
    case Value::Type::Bool: out += v.asBool() ? "true" : "false"; break;
    case Value::Type::Number: {
        const double d = v.asNumber();
        char buf[32];
        if (!std::isfinite(d)) out += "null";
        else if (d == std::floor(d) && std::fabs(d) < 9.007199254740992e15) std::snprintf(buf, sizeof buf, "%.0f", d), out += buf;
        else std::snprintf(buf, sizeof buf, "%.17g", d), out += buf;
        break;
    }
    case Value::Type::String: out += quote(v.asString()); break;
    case Value::Type::Array: {
        out += '[';
        bool first = true;
        for (const Value &e : v.asArray()) {
            if (!first) out += ',';
            first = false;
            write(e, out);
        }
        out += ']';
        break;
    }
    case Value::Type::Object: {
        out += '{';
        bool first = true;
        for (const auto &[key, e] : v.asObject()) {
            if (!first) out += ',';
            first = false;
            out += quote(key);
            out += ':';
            write(e, out);
        }
        out += '}';
        break;
    }
    }
}

} // namespace

std::string quote(std::string_view s) {
    std::string out = "\"";
    for (size_t i = 0; i < s.size();) {
        const char c = s[i];
        const size_t n = utf8Length(s, i);
        if (n == 0) {
            out += "\\ufffd"; // not UTF-8: the replacement character
            i++;
            continue;
        }
        if (n > 1) {
            out.append(s, i, n);
            i += n;
            continue;
        }
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        default:
            if (static_cast<unsigned char>(c) < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof buf, "\\u%04x", c);
                out += buf;
            } else out += c;
        }
        i++;
    }
    return out + "\"";
}

std::string serialize(const Value &v) {
    std::string out;
    write(v, out);
    return out;
}

std::string pythonNumber(const Value &v, bool json) {
    if (v.isInteger()) return v.integerText();
    const double d = v.asNumber();
    if (std::isnan(d)) return json ? "NaN" : "nan";
    if (std::isinf(d)) return std::string(d < 0 ? "-" : "") + (json ? "Infinity" : "inf");
    // Python's repr: the shortest digits that read back the same, positional for exponents -4..15
    char buf[64];
    const auto r = std::to_chars(buf, buf + sizeof buf, d, std::chars_format::scientific);
    const std::string_view sci(buf, size_t(r.ptr - buf)); // "-1.2345e+06"
    const size_t e = sci.find('e');
    std::string_view mantissa = sci.substr(0, e);
    const bool negative = mantissa[0] == '-';
    if (negative) mantissa.remove_prefix(1);
    std::string digits(1, mantissa[0]);
    if (mantissa.size() > 2) digits += mantissa.substr(2);
    const int exp = std::atoi(std::string(sci.substr(e + 1)).c_str());
    std::string out = negative ? "-" : "";
    if (exp >= 16 || exp < -4) {
        out += digits.substr(0, 1);
        if (digits.size() > 1) out += "." + digits.substr(1);
        char tail[16];
        std::snprintf(tail, sizeof tail, "e%c%02d", exp < 0 ? '-' : '+', exp < 0 ? -exp : exp);
        return out + tail;
    }
    if (exp < 0) return out + "0." + std::string(size_t(-exp - 1), '0') + digits;
    if (digits.size() <= size_t(exp) + 1) return out + digits + std::string(size_t(exp) + 1 - digits.size(), '0') + ".0";
    return out + digits.substr(0, size_t(exp) + 1) + "." + digits.substr(size_t(exp) + 1);
}

std::string dumpsPython(const Value &v) {
    switch (v.type()) {
    case Value::Type::Number: return pythonNumber(v, true);
    case Value::Type::Array: {
        std::string out = "[";
        for (const Value &e : v.asArray()) out += (out.size() > 1 ? ", " : "") + dumpsPython(e);
        return out + "]";
    }
    case Value::Type::Object: {
        std::string out = "{";
        for (const auto &[key, e] : v.asObject()) out += (out.size() > 1 ? ", " : "") + quote(key) + ": " + dumpsPython(e);
        return out + "}";
    }
    default: return serialize(v);
    }
}

} // namespace pi::json
