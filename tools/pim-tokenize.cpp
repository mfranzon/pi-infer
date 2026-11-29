// pim-tokenize <model.pim | tokenizer.json> <text>
// pim-tokenize <model.pim | tokenizer.json> --check <fixtures.json>
//
// Prints the tokens of a text, or checks the tokenizer against fixtures written by
// tools/gen-tokenizer-fixtures.py from Hugging Face `tokenizers`: pre-tokenizer pieces, ids and decode.

#include "mapped_file.hpp"
#include "model_file.hpp"
#include "tokenizer.hpp"

#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

using namespace pi;

static double secondsSince(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

static std::string escaped(std::string_view bytes) {
    std::string s = "\"";
    for (unsigned char c : bytes) {
        if (c == '\n') s += "\\n";
        else if (c == '\r') s += "\\r";
        else if (c == '\t') s += "\\t";
        else if (c == '"' || c == '\\') s += '\\', s += char(c);
        else if (c < 0x20 || c == 0x7F) {
            char hex[8];
            std::snprintf(hex, sizeof hex, "\\x%02X", c);
            s += hex;
        } else s += char(c);
    }
    return s + "\"";
}

static std::string idsText(const std::vector<int32_t> &ids) {
    std::string s;
    for (size_t i = 0; i < ids.size(); i++) s += (i ? " " : "") + std::to_string(ids[i]);
    return s;
}

static int check(const Tokenizer &tok, const std::string &path) {
    const json::Value fixtures = json::parse(readTextFile(path));
    const json::Value::Array &cases = fixtures["cases"].asArray();
    size_t failures = 0, bytes = 0, tokens = 0;
    double encodeSeconds = 0;
    for (size_t c = 0; c < cases.size(); c++) {
        const std::string &text = cases[c]["text"].asString();
        const auto report = [&](const char *what, const std::string &detail) {
            if (failures++ < 10) std::printf("FAIL case %zu %s %s\n  %s\n", c, what, escaped(text).c_str(), detail.c_str());
        };

        if (const json::Value *pieces = cases[c].find("pieces")) {
            std::vector<int32_t> expected, got;
            for (const json::Value &p : pieces->asArray()) expected.push_back(static_cast<int32_t>(p.asInt()));
            for (std::string_view p : preTokenize(text)) got.push_back(static_cast<int32_t>(p.size()));
            if (got != expected) report("pieces", "piece byte lengths " + idsText(got) + "\n  HF: " + idsText(expected));
        }

        std::vector<int32_t> expected;
        for (const json::Value &id : cases[c]["ids"].asArray()) expected.push_back(static_cast<int32_t>(id.asInt()));
        const auto start = std::chrono::steady_clock::now();
        const std::vector<int32_t> got = tok.encode(text);
        encodeSeconds += secondsSince(start);
        bytes += text.size();
        tokens += got.size();
        if (got != expected) report("ids", idsText(got) + "\n  HF: " + idsText(expected));

        const std::string &decoded = cases[c]["decoded"].asString();
        if (tok.decode(expected) != decoded) report("decode", escaped(tok.decode(expected)) + "\n  HF: " + escaped(decoded));
    }
    std::printf("%zu cases, %zu failures; encoded %zu bytes into %zu tokens at %.1f MB/s\n", cases.size(), failures, bytes,
        tokens, double(bytes) / encodeSeconds / 1e6);
    return failures ? 1 : 0;
}

static Tokenizer loadTokenizer(const std::string &path) {
    if (path.ends_with(".pim")) return Tokenizer::fromJsonText(ModelFile(path).file("tokenizer.json"));
    return Tokenizer::load(path);
}

int main(int argc, char **argv) {
    if (argc != 3 && !(argc == 4 && std::string(argv[2]) == "--check")) {
        std::fprintf(stderr, "usage: pim-tokenize <model.pim | tokenizer.json> <text>\n"
                             "       pim-tokenize <model.pim | tokenizer.json> --check <fixtures.json>\n");
        return 2;
    }
    try {
        const auto start = std::chrono::steady_clock::now();
        const Tokenizer tok = loadTokenizer(argv[1]);
        std::fprintf(stderr, "loaded %zu tokens in %.2f s\n", tok.vocabSize(), secondsSince(start));
        if (argc == 4) return check(tok, argv[3]);

        const std::vector<int32_t> ids = tok.encode(argv[2]);
        for (int32_t id : ids) std::printf("%7d  %s\n", id, escaped(tok.tokenBytes(id)).c_str());
        std::printf("%zu tokens\n", ids.size());
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
