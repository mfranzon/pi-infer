#include "tokenizer.hpp"

#include "mapped_file.hpp"
#include "unicode.hpp"

#include <algorithm>
#include <queue>
#include <stdexcept>

namespace pi {

using unicode::CharClass;

// The split patterns this file matches by hand: LFM3's (\p{N}{1,3}), Qwen3's (one digit), Qwen4's (one digit,
// combining marks inside words).
static constexpr std::string_view kSplitPatterns[] = {
    R"re((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)re",
    R"re((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)re",
    R"re((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)re",
};
static constexpr size_t kSplitDigits[] = {3, 1, 1};
static constexpr bool kSplitMarks[] = {false, false, true};

namespace {

struct Char {
    uint32_t cp;
    CharClass cls;
    uint32_t offset; // byte offset in the text
};

bool isNewline(const Char &c) { return c.cp == '\r' || c.cp == '\n'; }

// (?i:...) folds case with Unicode rules: besides ASCII, U+017F LONG S matches "s".
// tools/gen-unicode-tables.py checks this against HF.
char foldContraction(uint32_t cp) {
    if (cp == 0x17F) return 's';
    if (cp >= 'A' && cp <= 'Z') return static_cast<char>(cp - 'A' + 'a');
    if (cp >= 'a' && cp <= 'z') return static_cast<char>(cp);
    return 0;
}

// Length in characters of the regex match at chars[i], trying the alternatives in order like a
// backtracking engine would.
size_t matchAt(const std::vector<Char> &chars, size_t i, size_t maxDigits) {
    const size_t n = chars.size();
    const auto cls = [&](size_t k) { return chars[k].cls; };

    // (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if (chars[i].cp == '\'' && i + 1 < n) {
        const char a = foldContraction(chars[i + 1].cp);
        if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
        if (i + 2 < n) {
            const char b = foldContraction(chars[i + 2].cp);
            if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return 3;
        }
    }

    // [^\r\n\p{L}\p{N}]?\p{L}+, or with marks [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ (a mark can also be the prefix).
    // Without marks there are none: preTokenize makes them Other.
    {
        const auto word = [&](size_t k) { return cls(k) == CharClass::Letter || cls(k) == CharClass::Mark; };
        size_t j = i;
        if (cls(i) != CharClass::Letter && cls(i) != CharClass::Number && !isNewline(chars[i]) && i + 1 < n && word(i + 1))
            j = i + 1;
        if (word(j)) {
            while (j < n && word(j)) j++;
            return j - i;
        }
    }

    // \p{N}{1,maxDigits}
    if (cls(i) == CharClass::Number) {
        size_t j = i;
        while (j < n && j - i < maxDigits && cls(j) == CharClass::Number) j++;
        return j - i;
    }

    // ' ?[^\s\p{L}\p{N}]+[\r\n]*', or with marks ' ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*'
    {
        size_t j = i;
        if (chars[i].cp == ' ' && i + 1 < n && cls(i + 1) == CharClass::Other) j = i + 1;
        if (cls(j) == CharClass::Other) {
            while (j < n && cls(j) == CharClass::Other) j++;
            while (j < n && isNewline(chars[j])) j++;
            return j - i;
        }
    }

    // Everything left starts with whitespace (every character is a letter, mark, number, space or other).
    size_t end = i;
    while (end < n && cls(end) == CharClass::Space) end++;

    // \s*[\r\n]+ : backtracks to the last newline of the whitespace run.
    for (size_t k = end; k > i; k--)
        if (isNewline(chars[k - 1])) return k - i;

    // \s+(?!\S) : the whole run at the end of the text, else all of it but the last character.
    if (end == n) return end - i;
    if (end - i >= 2) return end - i - 1;

    // \s+ (and a guard: never return an empty match)
    return std::max<size_t>(end - i, 1);
}

// bytes_to_unicode() from GPT-2: the printable character standing for each byte in vocab strings.
std::array<uint32_t, 256> byteLevelChars() {
    std::array<uint32_t, 256> chars{};
    uint32_t next = 256;
    for (uint32_t b = 0; b < 256; b++) {
        const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        chars[b] = printable ? b : next++;
    }
    return chars;
}

// "Ġhello" -> " hello". Throws on characters outside the byte-level alphabet.
std::string byteLevelDecode(std::string_view token) {
    static const std::vector<int> charToByte = [] {
        std::vector<int> table(512, -1);
        const auto chars = byteLevelChars();
        for (int b = 0; b < 256; b++) table[chars[b]] = b;
        return table;
    }();
    std::string bytes;
    for (size_t pos = 0, len; pos < token.size(); pos += len) {
        const uint32_t cp = unicode::decodeUtf8(token, pos, len);
        if (cp >= charToByte.size() || charToByte[cp] < 0)
            throw std::runtime_error("tokenizer: not a byte-level token: " + std::string(token));
        bytes.push_back(static_cast<char>(charToByte[cp]));
    }
    return bytes;
}

void require(bool ok, const std::string &what) {
    if (!ok) throw std::runtime_error("tokenizer: unsupported tokenizer.json: " + what);
}

bool isNullOr(const json::Value *v, bool value) { return !v || v->isNull() || (v->isBool() && v->asBool() == value); }

struct Pipeline {
    bool nfc = false;
    size_t maxDigits = 3;
    bool marksInWords = false;
};

Pipeline checkPipeline(const json::Value &root) {
    Pipeline pipeline;
    const json::Value *normalizer = root.find("normalizer");
    pipeline.nfc = normalizer && !normalizer->isNull();
    require(!pipeline.nfc || (*normalizer)["type"].asString() == "NFC", "normalizer");

    const json::Value &pre = root["pre_tokenizer"];
    require(pre["type"].asString() == "Sequence" && pre["pretokenizers"].size() == 2, "pre_tokenizer");
    const json::Value &split = pre["pretokenizers"][0];
    require(split["type"].asString() == "Split" && split["behavior"].asString() == "Isolated" &&
                !split["invert"].asBool(),
        "pre_tokenizer split");
    const json::Value *pattern = split["pattern"].find("Regex");
    require(pattern, "split pattern");
    const auto known = std::find(std::begin(kSplitPatterns), std::end(kSplitPatterns), pattern->asString());
    require(known != std::end(kSplitPatterns), "split pattern");
    pipeline.maxDigits = kSplitDigits[known - std::begin(kSplitPatterns)];
    pipeline.marksInWords = kSplitMarks[known - std::begin(kSplitPatterns)];
    const json::Value &byteLevel = pre["pretokenizers"][1];
    require(byteLevel["type"].asString() == "ByteLevel" && !byteLevel["add_prefix_space"].asBool() &&
                !byteLevel["use_regex"].asBool(),
        "pre_tokenizer byte level");

    const json::Value &model = root["model"];
    require(model["type"].asString() == "BPE", "model type");
    require(isNullOr(model.find("byte_fallback"), false) && isNullOr(model.find("fuse_unk"), false), "byte fallback");
    require(isNullOr(model.find("dropout"), false), "dropout");
    for (const char *key : {"continuing_subword_prefix", "end_of_word_suffix"}) {
        const json::Value *v = model.find(key);
        require(!v || v->isNull() || v->asString().empty(), key);
    }

    const json::Value *post = root.find("post_processor");
    require(!post || post->isNull() || (*post)["type"].asString() == "ByteLevel", "post_processor");
    require(root["decoder"]["type"].asString() == "ByteLevel", "decoder");
    return pipeline;
}

} // namespace

std::vector<std::string_view> preTokenize(std::string_view text, size_t maxDigits, bool marksInWords) {
    std::vector<Char> chars;
    chars.reserve(text.size());
    for (size_t pos = 0, len; pos < text.size(); pos += len) {
        const uint32_t cp = unicode::decodeUtf8(text, pos, len);
        CharClass cls = cp == unicode::kInvalid ? CharClass::Other : unicode::charClass(cp);
        if (cls == CharClass::Mark && !marksInWords) cls = CharClass::Other;
        chars.push_back({cp, cls, static_cast<uint32_t>(pos)});
    }
    std::vector<std::string_view> pieces;
    for (size_t i = 0; i < chars.size();) {
        const size_t j = i + matchAt(chars, i, maxDigits);
        const size_t end = j < chars.size() ? chars[j].offset : text.size();
        pieces.push_back(text.substr(chars[i].offset, end - chars[i].offset));
        i = j;
    }
    return pieces;
}

Tokenizer Tokenizer::load(const std::string &path) { return fromJsonText(readTextFile(path)); }

Tokenizer Tokenizer::fromJsonText(std::string_view text) { return Tokenizer(json::parse(text)); }

Tokenizer::Tokenizer(const json::Value &root) {
    const Pipeline pipeline = checkPipeline(root);
    nfc_ = pipeline.nfc;
    maxDigits_ = pipeline.maxDigits;
    marksInWords_ = pipeline.marksInWords;
    const json::Value &model = root["model"];
    const json::Value *ignoreMerges = model.find("ignore_merges");
    ignoreMerges_ = ignoreMerges && ignoreMerges->asBool();

    const auto setToken = [&](int64_t id, std::string bytes) {
        require(id >= 0 && id < (1 << 30), "token id " + std::to_string(id));
        if (static_cast<size_t>(id) >= bytes_.size()) bytes_.resize(id + 1), special_.resize(id + 1), isAdded_.resize(id + 1);
        bytes_[id] = std::move(bytes);
    };

    byteIds_.fill(-1);
    for (const auto &[token, idValue] : model["vocab"].asObject()) {
        const int64_t id = idValue.asInt();
        std::string bytes = byteLevelDecode(token);
        if (bytes.size() == 1) byteIds_[static_cast<uint8_t>(bytes[0])] = static_cast<int32_t>(id);
        require(bpeIds_.emplace(bytes, static_cast<int32_t>(id)).second, "duplicate token " + token);
        setToken(id, std::move(bytes));
    }

    const json::Value::Array &merges = model["merges"].asArray();
    merges_.reserve(merges.size());
    const auto idOf = [&](const std::string &bytes) {
        const auto it = bpeIds_.find(bytes);
        require(it != bpeIds_.end(), "merge uses a token missing from the vocab");
        return it->second;
    };
    for (size_t rank = 0; rank < merges.size(); rank++) {
        std::string a, b;
        if (merges[rank].isArray()) {
            a = merges[rank][0].asString(), b = merges[rank][1].asString();
        } else { // older format: "a b"
            const std::string &s = merges[rank].asString();
            const size_t space = s.find(' ');
            require(space != std::string::npos, "merge " + s);
            a = s.substr(0, space), b = s.substr(space + 1);
        }
        const std::string left = byteLevelDecode(a), right = byteLevelDecode(b);
        const uint64_t key = (uint64_t(uint32_t(idOf(left))) << 32) | uint32_t(idOf(right));
        // A repeated pair keeps the last rank, like HF's HashMap collect.
        merges_[key] = Merge{static_cast<int32_t>(rank), idOf(left + right)};
    }

    for (const json::Value &t : root["added_tokens"].asArray()) {
        for (const char *flag : {"lstrip", "rstrip", "single_word"})
            require(!t[flag].asBool(), std::string("added token ") + flag);
        const std::string &content = t["content"].asString();
        require(!content.empty(), "empty added token");
        const int32_t id = static_cast<int32_t>(t["id"].asInt());
        setToken(id, content);
        special_[id] = t["special"].asBool();
        isAdded_[id] = true;
        added_.push_back({content, id});
    }
    std::stable_sort(added_.begin(), added_.end(),
        [](const AddedToken &a, const AddedToken &b) { return a.content.size() > b.content.size(); });
    require(added_.size() <= UINT16_MAX, "too many added tokens");
    for (size_t i = 0; i < added_.size(); i++)
        addedByFirstByte_[static_cast<uint8_t>(added_[i].content[0])].push_back(static_cast<uint16_t>(i));
}

const Tokenizer::Merge *Tokenizer::findMerge(int32_t left, int32_t right) const {
    const auto it = merges_.find((uint64_t(uint32_t(left)) << 32) | uint32_t(right));
    return it == merges_.end() ? nullptr : &it->second;
}

// HF's Word::merge_all: always apply the lowest-ranked merge, leftmost first among equal ranks.
void Tokenizer::encodeWord(std::string_view word, std::vector<int32_t> &out) const {
    if (ignoreMerges_) {
        const auto it = bpeIds_.find(word);
        if (it != bpeIds_.end()) {
            out.push_back(it->second);
            return;
        }
    }

    struct Symbol {
        int32_t id, prev, next;
        bool alive;
    };
    const int32_t n = static_cast<int32_t>(word.size());
    if (n == 0) return;
    std::vector<Symbol> symbols(n);
    for (int32_t i = 0; i < n; i++) {
        const int32_t id = byteIds_[static_cast<uint8_t>(word[i])];
        if (id < 0) throw std::runtime_error("tokenizer: no token for byte " + std::to_string(uint8_t(word[i])));
        symbols[i] = {id, i - 1, i + 1 < n ? i + 1 : -1, true};
    }

    struct Candidate {
        int32_t rank, pos, id;
        bool operator>(const Candidate &o) const { return rank != o.rank ? rank > o.rank : pos > o.pos; }
    };
    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> queue;
    const auto consider = [&](int32_t pos) {
        if (pos < 0 || symbols[pos].next < 0) return;
        if (const Merge *m = findMerge(symbols[pos].id, symbols[symbols[pos].next].id))
            queue.push({m->rank, pos, m->id});
    };
    for (int32_t i = 0; i + 1 < n; i++) consider(i);

    while (!queue.empty()) {
        const Candidate top = queue.top();
        queue.pop();
        Symbol &left = symbols[top.pos];
        if (!left.alive || left.next < 0) continue;
        Symbol &right = symbols[left.next];
        const Merge *m = findMerge(left.id, right.id);
        if (!m || m->id != top.id) continue; // stale: a neighbour was merged since

        left.id = top.id;
        right.alive = false;
        left.next = right.next;
        if (right.next >= 0) symbols[right.next].prev = top.pos;
        consider(left.prev);
        consider(top.pos);
    }

    for (int32_t i = 0; i >= 0; i = symbols[i].next) out.push_back(symbols[i].id);
}

void Tokenizer::encodeSegment(std::string_view segment, std::vector<int32_t> &out) const {
    if (nfc_) {
        const std::string normalized = unicode::nfc(segment);
        for (std::string_view piece : preTokenize(normalized, maxDigits_, marksInWords_)) encodeWord(piece, out);
    } else {
        for (std::string_view piece : preTokenize(segment, maxDigits_, marksInWords_)) encodeWord(piece, out);
    }
}

std::vector<int32_t> Tokenizer::encode(std::string_view text) const {
    std::vector<int32_t> ids;
    size_t start = 0;
    for (size_t i = 0; i < text.size();) {
        const AddedToken *match = nullptr;
        for (uint16_t k : addedByFirstByte_[static_cast<uint8_t>(text[i])]) { // longest first
            if (text.substr(i).starts_with(added_[k].content)) {
                match = &added_[k];
                break;
            }
        }
        if (!match) {
            i++;
            continue;
        }
        encodeSegment(text.substr(start, i - start), ids);
        ids.push_back(match->id);
        i += match->content.size();
        start = i;
    }
    encodeSegment(text.substr(start), ids);
    return ids;
}

const std::string &Tokenizer::tokenBytes(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= bytes_.size())
        throw std::out_of_range("tokenizer: token id " + std::to_string(id) + " out of range");
    return bytes_[id];
}

std::string Tokenizer::decode(std::span<const int32_t> ids) const {
    std::string text;
    for (int32_t id : ids) text += tokenBytes(id);
    return text;
}

int32_t Tokenizer::addedTokenId(std::string_view content) const {
    for (const AddedToken &t : added_)
        if (t.content == content) return t.id;
    return -1;
}

} // namespace pi
