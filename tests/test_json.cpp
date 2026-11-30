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

// As Python's json.dumps writes them (HF templates' tojson)
TEST(json_dumps_python) {
    using pi::json::dumpsPython;
    CHECK(dumpsPython(parse(R"({"a":[1,2.0,-0.0,"\u00e9\n"],"b":{},"c":null,"d":true})")) ==
        "{\"a\": [1, 2.0, -0.0, \"\xC3\xA9\\n\"], \"b\": {}, \"c\": null, \"d\": true}");
    const char *numbers[][2] = {{"0.1", "0.1"}, {"1e-7", "1e-07"}, {"1e16", "1e+16"}, {"1E15", "1000000000000000.0"},
        {"0.0001", "0.0001"}, {"0.00001", "1e-05"}, {"123456789.125", "123456789.125"}, {"2.5e20", "2.5e+20"},
        {"-1.5e-300", "-1.5e-300"}, {"12345678901234567890123", "12345678901234567890123"}, {"-0", "0"}, {"1e999", "Infinity"},
        {"0.30000000000000004", "0.30000000000000004"}, {"5e-324", "5e-324"}, {"1.7976931348623157e308", "1.7976931348623157e+308"}};
    for (const auto &[in, out] : numbers) {
        if (dumpsPython(parse(in)) != out) std::fprintf(stderr, "%s -> %s, want %s\n", in, dumpsPython(parse(in)).c_str(), out);
        CHECK(dumpsPython(parse(in)) == out);
    }
    CHECK(pi::json::pythonNumber(parse("1e999")) == "inf");
    CHECK(parse("3").isInteger() && !parse("3.0").isInteger() && !parse("3e0").isInteger());
}
