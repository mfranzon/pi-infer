#pragma once

#include "json.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace pi {

// The pieces the split regex cuts text into before BPE, in order and covering all of it:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// Invalid UTF-8 bytes count as one "other" character each.
std::vector<std::string_view> preTokenize(std::string_view text);

// Byte-level BPE from a Hugging Face tokenizer.json, giving the same ids as HF `tokenizers`.
// Only the pipeline LFM3 uses is implemented (no normalizer, the split regex above, byte-level
// BPE, no post-processor tokens); a tokenizer.json that asks for anything else is rejected.
class Tokenizer {
public:
    static Tokenizer load(const std::string &tokenizerJsonPath);
    static Tokenizer fromJsonText(std::string_view tokenizerJson); // e.g. ModelFile::file("tokenizer.json")
    explicit Tokenizer(const json::Value &tokenizerJson);

    // Added tokens ("<|im_start|>", "<think>", ...) written in the text become their ids.
    std::vector<int32_t> encode(std::string_view text) const;
    // Raw bytes: a multi-byte character can be split across tokens, so this may not be valid UTF-8.
    std::string decode(std::span<const int32_t> ids) const;
    const std::string &tokenBytes(int32_t id) const;

    size_t vocabSize() const { return bytes_.size(); }
    int32_t addedTokenId(std::string_view content) const; // -1 if there is none
    bool isSpecial(int32_t id) const { return special_.at(id); }
    bool isAdded(int32_t id) const { return isAdded_.at(id); } // "<|im_end|>", "<think>", ...: not BPE text

private:
    struct StringHash {
        using is_transparent = void;
        size_t operator()(std::string_view s) const { return std::hash<std::string_view>{}(s); }
    };
    struct Merge {
        int32_t rank, id;
    };
    struct AddedToken {
        std::string content;
        int32_t id;
    };

    void encodeWord(std::string_view word, std::vector<int32_t> &out) const;
    void encodeSegment(std::string_view segment, std::vector<int32_t> &out) const;
    const Merge *findMerge(int32_t left, int32_t right) const;

    std::vector<std::string> bytes_; // token id -> the bytes it stands for
    std::vector<bool> special_, isAdded_;
    std::unordered_map<std::string, int32_t, StringHash, std::equal_to<>> bpeIds_; // bytes -> BPE token
    std::array<int32_t, 256> byteIds_;                                             // -1: no token
    std::unordered_map<uint64_t, Merge> merges_;                                    // (left << 32 | right)
    bool ignoreMerges_ = false;
    std::vector<AddedToken> added_;                   // longest first
    std::array<std::vector<uint16_t>, 256> addedByFirstByte_; // indices into added_
};

} // namespace pi
