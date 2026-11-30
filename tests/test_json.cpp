#include "json.hpp"
#include "test.hpp"

using pi::json::parse;

TEST(json_values) {
    const auto v = parse(R"( {"a": 1, "b": [true, false, null], "c": -2.5e2, "d": "x", "e": {}} )");
    CHECK(v["a"].asInt() == 1);
    CHECK(v["b"].size() == 3);
    CHECK(v["b"][0].asBool());
    CHECK(!v["b"][1].asBool());
    CHECK(v["b"][2].isNull());
    CHECK(v["c"].asNumber() == -250.0);
    CHECK(v["d"].asString() == "x");
    CHECK(v["e"].size() == 0);
    CHECK(v.find("missing") == nullptr);
    CHECK(v.asObject()[1].first == "b"); // document order
}

TEST(json_strings) {
    CHECK(parse(R"("a\"b\\c\/d\n")").asString() == "a\"b\\c/d\n");
    CHECK(parse(R"("\u00e9")").asString() == "\xC3\xA9");
    CHECK(parse(R"("\u20ac")").asString() == "\xE2\x82\xAC");
    CHECK(parse(R"("\ud83d\ude00")").asString() == "\xF0\x9F\x98\x80");
    CHECK(parse("\"\xC4\xA0hello\"").asString() == "\xC4\xA0hello"); // raw UTF-8 passes through
}

TEST(json_numbers) {
    CHECK(parse("0").asInt() == 0);
    CHECK(parse("-0.5").asNumber() == -0.5);
    CHECK(parse("1e-05").asNumber() == 1e-05);
    CHECK(parse("262144").asInt() == 262144);
    CHECK_THROWS(parse("1.5").asInt());
}

TEST(json_errors) {
    CHECK_THROWS(parse(""));
    CHECK_THROWS(parse("[1, 2,]"));
    CHECK_THROWS(parse("{\"a\" 1}"));
    CHECK_THROWS(parse("01"));
    CHECK_THROWS(parse("1."));
    CHECK_THROWS(parse("\"\\ud83d\""));
    CHECK_THROWS(parse("\"\\ude00\""));
    CHECK_THROWS(parse("\"a\nb\""));
    CHECK_THROWS(parse("[1] 2"));
    CHECK_THROWS(parse("tru"));
    CHECK_THROWS(parse(std::string(1000, '[')));
    CHECK_THROWS(parse("{}")["a"]);
    CHECK_THROWS(parse("1").asString());
}

TEST(json_serialize) {
    using pi::json::Value;
    const Value v = Value::object({{"a", Value::number(1)}, {"b", Value::number(0.5)}, {"c", Value::string("x\"\\\n\x01é")},
        {"d", Value::array({Value(), Value::boolean(true)})}, {"e", Value::number(-3e20)}});
    const std::string s = pi::json::serialize(v);
    CHECK(s == "{\"a\":1,\"b\":0.5,\"c\":\"x\\\"\\\\\\n\\u0001é\",\"d\":[null,true],\"e\":-3e+20}");
    CHECK(pi::json::serialize(pi::json::parse(s)) == s); // round trip
    CHECK(pi::json::quote("ok\xff\xc3") == "\"ok\\ufffd\\ufffd\""); // invalid and truncated UTF-8
    CHECK(pi::json::quote("\xed\xa0\x80") == "\"\\ufffd\\ufffd\\ufffd\""); // a surrogate is not UTF-8
}
