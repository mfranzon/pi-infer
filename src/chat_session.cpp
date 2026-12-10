#include "chat_session.hpp"

#include <algorithm>
#include <chrono>
#include <optional>
#include <stdexcept>

namespace pi {

namespace {

using Clock = std::chrono::steady_clock;
double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

bool isSpace(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

} // namespace

size_t completeUtf8(std::string_view b) {
    // look back at most 3 bytes for the start of the last sequence
    for (size_t back = 1; back <= std::min<size_t>(4, b.size()); back++) {
        const unsigned char c = static_cast<unsigned char>(b[b.size() - back]);
        if ((c & 0xC0) == 0x80) continue; // continuation byte
        const size_t need = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 1;
        return back >= need ? b.size() : b.size() - back;
    }
    return b.size();
}

ChatSession::ChatSession(Engine &engine, const Tokenizer &tokenizer, std::vector<int32_t> eos)
    : engine_(engine), tokenizer_(tokenizer), eos_(std::move(eos)), thinkStart_(tokenizer.addedTokenId("<think>")),
      thinkEnd_(tokenizer.addedTokenId("</think>")) {
    if (eos_.empty()) throw std::runtime_error("chat: the model has no end token");
}

void ChatSession::reset() {
    engine_.reset();
    sequence_.clear();
    checkpoint_ = {};
}

AssistantReply ChatSession::reply(const std::vector<ChatMessage> &messages, const ChatOptions &options,
    Sampler &sampler, int maxTokens, const std::function<bool(std::string_view, bool)> &onText, Stats *stats,
    const JsonSchema *format) {
    Stats s;
    ChatOptions render = options;
    render.addGenerationPrompt = true;
    std::vector<int32_t> tokens = tokenizer_.encode(renderChat(messages, render));
    s.promptTokens = tokens.size();
    if (tokens.size() >= size_t(engine_.maxContext()))
        throw std::runtime_error("chat: the conversation (" + std::to_string(tokens.size()) + " tokens) does not fit the " +
            std::to_string(engine_.maxContext()) + "-token context");

    // keep what the engine already has: all of it, back to the checkpoint, or nothing
    const size_t common = size_t(std::mismatch(tokens.begin(), tokens.end(), sequence_.begin(), sequence_.end()).first -
        tokens.begin());
    if (common == sequence_.size() && common < tokens.size()) {
        // appending
    } else if (checkpoint_.position >= 0 && size_t(checkpoint_.position) <= common && size_t(checkpoint_.position) < tokens.size()) {
        engine_.restore(checkpoint_);
        sequence_.resize(size_t(checkpoint_.position));
    } else {
        engine_.reset();
        sequence_.clear();
    }
    s.reusedTokens = sequence_.size();

    engine_.setLogitCandidates(sampler.logitsNeeded(format != nullptr)); // a cluster's head sends only what the draw needs
    auto start = Clock::now();
    // the logits past the tokenizer's ids (the embedding's padding rows) are never sampled
    const size_t vocab = std::min(size_t(engine_.vocabSize()), tokenizer_.vocabSize());
    std::span<const float> logits = engine_.prefill(std::span(tokens).subspan(sequence_.size())).first(vocab);
    sequence_ = tokens;
    checkpoint_ = engine_.checkpoint();
    s.prefillSeconds = since(start);

    // generate; `tokens` grows into the whole sequence (the repetition penalty's history)
    start = Clock::now();
    bool thinking = options.enableThinking, atStart = true;
    std::string pending, text;
    AssistantReply reply;
    if (thinking) reply.thinking = "";
    const auto emit = [&](bool flush) {
        const size_t n = flush ? pending.size() : completeUtf8(pending);
        std::string_view piece(pending.data(), n);
        // like the response template: no newline right after <think>, no whitespace right after </think>
        if (atStart && thinking && !piece.empty() && piece[0] == '\n') piece.remove_prefix(1);
        if (atStart && !thinking)
            while (!piece.empty() && isSpace(piece[0])) piece.remove_prefix(1);
        bool go = true;
        if (!piece.empty()) {
            atStart = false;
            (thinking ? *reply.thinking : reply.content) += piece;
            go = onText(piece, thinking);
        }
        pending.erase(0, n);
        return go;
    };
    // a JSON answer: only tokens the matcher accepts, the end token once the value is whole
    std::optional<JsonMatcher> json;
    if (format && !thinking) json.emplace(*format);
    const auto isEnd = [&](int32_t t) { return std::find(eos_.begin(), eos_.end(), t) != eos_.end(); };
    const auto allowed = [&](int32_t t) {
        if (isEnd(t)) return json->complete();
        const std::string &bytes = tokenizer_.tokenBytes(t);
        return !tokenizer_.isAdded(t) && !bytes.empty() && json->accepts(bytes);
    };
    s.finish = Stats::Finish::Length;
    for (int i = 0; i < maxTokens; i++) {
        const int32_t whileThinking[] = {thinkStart_}, otherwise[] = {thinkStart_, thinkEnd_};
        const std::span<const int32_t> banned = thinking ? std::span<const int32_t>(whileThinking) : otherwise;
        const int32_t next = json ? sampler.sample(logits, tokens, banned, allowed) : sampler.sample(logits, tokens, banned);
        if (isEnd(next)) {
            s.finish = Stats::Finish::Stop;
            break;
        }
        s.generatedTokens++;
        tokens.push_back(next);
        if (thinking && next == thinkEnd_) {
            emit(true);
            thinking = false, atStart = true;
            if (format) json.emplace(*format);
        } else {
            pending += tokenizer_.tokenBytes(next);
            if (json) json->feed(tokenizer_.tokenBytes(next));
            if (!emit(false)) {
                s.finish = Stats::Finish::Cancelled;
                break;
            }
            if (json && json->finished()) {
                s.finish = Stats::Finish::Stop;
                break;
            }
        }
        if (engine_.position() + 1 >= engine_.maxContext()) break; // Length
        logits = engine_.decode(next).first(vocab);
        sequence_.push_back(next);
    }
    emit(true);
    s.generateSeconds = since(start);
    if (stats) *stats = s;
    return reply;
}

} // namespace pi
