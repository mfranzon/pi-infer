#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// A small JSON reader (enough for HF config.json, safetensors headers and tokenizer.json) and writer.
namespace pi::json {

struct Error : std::runtime_error {
    using std::runtime_error::runtime_error;
};

class Value {
public:
    enum class Type : uint8_t { Null, Bool, Number, String, Array, Object };
    using Array = std::vector<Value>;
    using Object = std::vector<std::pair<std::string, Value>>; // in document order

    Value() = default;
    static Value boolean(bool b);
    static Value number(double n);
    static Value string(std::string s);
    static Value array(Array a);
    static Value object(Object o);

    Type type() const { return type_; }
    bool isNull() const { return type_ == Type::Null; }
    bool isBool() const { return type_ == Type::Bool; }
    bool isNumber() const { return type_ == Type::Number; }
    bool isString() const { return type_ == Type::String; }
    bool isArray() const { return type_ == Type::Array; }
    bool isObject() const { return type_ == Type::Object; }

    bool asBool() const;
    double asNumber() const;
    int64_t asInt() const; // throws unless the number is a whole number that fits exactly
    const std::string &asString() const;
    const Array &asArray() const;
    const Object &asObject() const;

    // Object member, or nullptr. Linear: fine for configs, iterate asObject() for big objects.
    const Value *find(std::string_view key) const;
    const Value &operator[](std::string_view key) const; // throws if missing
    const Value &operator[](size_t index) const;         // throws if out of range
    size_t size() const;                                 // array or object length

private:
    Type type_ = Type::Null;
    bool bool_ = false;
    double number_ = 0.0;
    std::string string_;
    Array array_;
    Object object_;
};

Value parse(std::string_view text);

// Compact JSON. Strings are written as UTF-8; bytes that are not valid UTF-8 become U+FFFD.
std::string serialize(const Value &value);
std::string quote(std::string_view text); // a JSON string literal

} // namespace pi::json
