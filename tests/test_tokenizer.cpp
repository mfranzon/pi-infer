#include "test.hpp"
#include "tokenizer.hpp"
#include "unicode.hpp"

using namespace pi;
using unicode::CharClass;

using Pieces = std::vector<std::string_view>;

TEST(unicode_classes) {
    CHECK(unicode::charClass('a') == CharClass::Letter);
    CHECK(unicode::charClass(0x4F60) == CharClass::Letter); // 你
    CHECK(unicode::charClass('7') == CharClass::Number);
    CHECK(unicode::charClass(0xBD) == CharClass::Number);  // ½
    CHECK(unicode::charClass(0x3000) == CharClass::Space); // ideographic space
    CHECK(unicode::charClass(0x85) == CharClass::Space);
    CHECK(unicode::charClass(0x200B) == CharClass::Other); // zero width space is not \s
    CHECK(unicode::charClass('!') == CharClass::Other);
    CHECK(unicode::charClass(0x1F600) == CharClass::Other); // 😀
}

TEST(unicode_decode_utf8) {
    size_t len;
    CHECK(unicode::decodeUtf8("\xE2\x82\xAC", 0, len) == 0x20AC && len == 3);
    CHECK(unicode::decodeUtf8("\xF0\x9F\x98\x80", 0, len) == 0x1F600 && len == 4);
    CHECK(unicode::decodeUtf8("\xC0\xAF", 0, len) == unicode::kInvalid && len == 1);     // overlong
    CHECK(unicode::decodeUtf8("\xED\xA0\x80", 0, len) == unicode::kInvalid && len == 1); // surrogate
    CHECK(unicode::decodeUtf8("\xE2\x82", 0, len) == unicode::kInvalid && len == 1);     // truncated
    CHECK(unicode::decodeUtf8("\x80", 0, len) == unicode::kInvalid && len == 1);
}

// Expected pieces from HF tokenizers' pre_tokenize_str.
TEST(pretokenize_matches_hf) {
    CHECK(preTokenize("Hello world") == (Pieces{"Hello", " world"}));
    CHECK(preTokenize("I'm they're 'Sup '\xC5\xBFx") ==
          (Pieces{"I", "'m", " they", "'re", " '", "Sup", " '", "\xC5\xBFx"}));
    CHECK(preTokenize("a  b\t\tc   ") == (Pieces{"a", " ", " b", "\t", "\tc", "   "}));
    CHECK(preTokenize("x\n\n  y\r\n z") == (Pieces{"x", "\n\n", " ", " y", "\r\n", " z"}));
    CHECK(preTokenize("12345 ab12") == (Pieces{"123", "45", " ab", "12"}));
    CHECK(preTokenize("foo!!\n\nbar") == (Pieces{"foo", "!!\n\n", "bar"}));
    CHECK(preTokenize("\xC2\xA0\xC2\xA0x") == (Pieces{"\xC2\xA0", "\xC2\xA0x"}));
    CHECK(preTokenize("\xE2\x82\xAC" "100 \xC2\xBD") == (Pieces{"\xE2\x82\xAC", "100", " ", "\xC2\xBD"}));
    CHECK(preTokenize("").empty());
}

TEST(pretokenize_one_digit) { // Qwen's pattern: \p{N} instead of \p{N}{1,3}
    CHECK(preTokenize("12345 ab12", 1) == (Pieces{"1", "2", "3", "4", "5", " ab", "1", "2"}));
    CHECK(preTokenize("x 7\xC2\xBD", 1) == (Pieces{"x", " ", "7", "\xC2\xBD"}));
}

TEST(pretokenize_marks_in_words) { // Qwen4's pattern: [\p{L}\p{M}]+; elsewhere a combining mark is "other"
    const std::string_view text = "cafe\xCC\x81\xCC\x81! \xCC\x81x";   // U+0301 COMBINING ACUTE ACCENT
    CHECK(preTokenize(text, 1, true) == (Pieces{"cafe\xCC\x81\xCC\x81", "!", " \xCC\x81x"}));
    CHECK(preTokenize(text, 1, false) == (Pieces{"cafe", "\xCC\x81\xCC\x81!", " \xCC\x81", "x"}));
}

// Expected strings from HF tokenizers' normalizers.NFC().
TEST(unicode_nfc) {
    CHECK(unicode::nfc("plain ascii") == "plain ascii");
    CHECK(unicode::nfc("caf\xC3\xA9") == "caf\xC3\xA9");                        // already composed
    CHECK(unicode::nfc("cafe\xCC\x81") == "caf\xC3\xA9");                       // e + U+0301
    CHECK(unicode::nfc("\xE2\x84\xAB") == "\xC3\x85");                          // U+212B ANGSTROM -> U+00C5
    CHECK(unicode::nfc("o\xCC\xA3\xCC\x82") == "\xE1\xBB\x99");               // o + dot below + circumflex
    CHECK(unicode::nfc("o\xCC\x82\xCC\xA3") == "\xE1\xBB\x99");               // either order
    CHECK(unicode::nfc("a\xCC\x96\xCC\x81") == "\xC3\xA1\xCC\x96");          // a + 0316 (220) + 0301 (230)
    CHECK(unicode::nfc("\xE1\x84\x80\xE1\x85\xA1\xE1\x86\xA8") == "\xEA\xB0\x81"); // jamo -> U+AC01
    CHECK(unicode::nfc("\xE0\xA5\x98") == "\xE0\xA4\x95\xE0\xA4\xBC");       // U+0958, a composition exclusion
    CHECK(unicode::nfc("e\xFF\xCC\x81") == "e\xFF\xCC\x81");                    // an invalid byte blocks
    CHECK(unicode::nfc("\xCC\x81" "e") == "\xCC\x81" "e");                              // no starter before the mark
}

TEST(pretokenize_invalid_utf8) {
    // Each invalid byte is an "other" character: they group like punctuation, nothing is lost.
    CHECK(preTokenize("ab\xFF\xFE cd") == (Pieces{"ab", "\xFF\xFE", " cd"}));
    CHECK(preTokenize("\xE2\x82") == (Pieces{"\xE2\x82"}));
}

// A tiny byte-level BPE: a b c aa ab bc abc " " cab, plus two added tokens.
static Tokenizer tinyTokenizer(bool ignoreMerges) {
    const std::string json = R"({
      "normalizer": null,
      "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
        {"type": "Split", "pattern": {"Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},
         "behavior": "Isolated", "invert": false},
        {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}]},
      "post_processor": {"type": "ByteLevel"},
      "decoder": {"type": "ByteLevel"},
      "model": {"type": "BPE", "dropout": null, "byte_fallback": false, "ignore_merges": )" +
                             std::string(ignoreMerges ? "true" : "false") + R"(,
        "vocab": {"a": 0, "b": 1, "c": 2, "aa": 3, "ab": 4, "bc": 5, "abc": 6, "Ġ": 7, "cab": 8},
        "merges": [["a", "a"], ["b", "c"], ["a", "b"], ["a", "bc"]]},
      "added_tokens": [
        {"id": 9, "content": "<x>", "special": true, "lstrip": false, "rstrip": false, "single_word": false, "normalized": false},
        {"id": 10, "content": "<xy>", "special": false, "lstrip": false, "rstrip": false, "single_word": false, "normalized": false}]
    })";
    return Tokenizer(json::parse(json));
}

using Ids = std::vector<int32_t>;

TEST(bpe_merge_order) {
    const Tokenizer tok = tinyTokenizer(false);
    CHECK(tok.encode("aaa") == (Ids{3, 0}));    // leftmost first among equal ranks
    CHECK(tok.encode("aaaa") == (Ids{3, 3}));
    CHECK(tok.encode("abc") == (Ids{6}));       // b+c (rank 1) before a+b (rank 2), then a+bc
    CHECK(tok.encode("cab") == (Ids{2, 4}));    // no merge makes "cab"
    CHECK(tok.encode("a b") == (Ids{0, 7, 1})); // " b" is one piece, but there is no merge for it
    CHECK(tok.vocabSize() == 11);
}

TEST(bpe_ignore_merges) {
    const Tokenizer tok = tinyTokenizer(true);
    CHECK(tok.encode("cab") == (Ids{8})); // whole piece is in the vocab
    CHECK(tok.encode("abc") == (Ids{6}));
}

TEST(tokenizer_added_tokens) {
    const Tokenizer tok = tinyTokenizer(false);
    CHECK(tok.encode("a<xy>b<x>") == (Ids{0, 10, 1, 9})); // longest match wins at the same start
    CHECK(tok.encode("<x><x>") == (Ids{9, 9}));
    CHECK(tok.addedTokenId("<x>") == 9);
    CHECK(tok.addedTokenId("<z>") == -1);
    CHECK(tok.isSpecial(9));
    CHECK(!tok.isSpecial(10));
    CHECK(!tok.isSpecial(6));
    CHECK_THROWS(tok.encode("<z>")); // '<', 'z' and '>' have no byte token in this vocab
}

TEST(tokenizer_decode) {
    const Tokenizer tok = tinyTokenizer(false);
    const Ids ids{6, 7, 9, 3, 10};
    CHECK(tok.decode(ids) == "abc <x>aa<xy>");
    CHECK(tok.tokenBytes(7) == " ");
    CHECK_THROWS(tok.tokenBytes(11));
    CHECK_THROWS(tok.tokenBytes(-1));
}

TEST(tokenizer_rejects_other_pipelines) {
    CHECK_THROWS(Tokenizer(json::parse(R"({"normalizer": {"type": "NFC"}})")));
    CHECK_THROWS(Tokenizer(json::parse("{}")));
}
