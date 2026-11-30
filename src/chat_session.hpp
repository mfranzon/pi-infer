#pragma once

#include "chat.hpp"
#include "json_grammar.hpp"
#include "lfm3_engine.hpp"
#include "sampler.hpp"
#include "tokenizer.hpp"

#include <functional>
#include <string_view>
#include <vector>

// Replies to a conversation with the engine, keeping what it has already processed: each call renders the
// whole conversation (src/chat.hpp), and only the part that differs from the engine's sequence is
// prefilled. The template drops earlier turns' thinking, so a new turn usually differs from what was
// generated right where the previous reply began: the engine is checkpointed at the end of every prompt and
// goes back there. Callers pass the full conversation each time (as an HTTP API receives it).
//
// One departure from HF generate(): the think tags are never sampled where the format has no place for
// them, <think> never (the prompt opens the block) and </think> only while thinking. With thinking off the
// 1.7B model otherwise sometimes ends an answer with a stray </think> and starts it again.
namespace pi {

class ChatSession {
public:
    ChatSession(Lfm3Engine &engine, const Tokenizer &tokenizer, std::vector<int32_t> eos);

    struct Stats {
        size_t promptTokens = 0;    // the rendered conversation
        size_t reusedTokens = 0;    // of which already in the engine
        size_t generatedTokens = 0; // the reply, the end token not counted
        double prefillSeconds = 0, generateSeconds = 0;
        enum class Finish { Stop, Length, Cancelled } finish = Finish::Stop;
    };

    // Streams the reply to `messages` through onText(text, isThinking): UTF-8 pieces, the thinking first
    // (when thinking is on) and then the answer, without the <think> tags. onText returns false to stop.
    // Ends at an end token, after maxTokens, or when the context is full.
    //
    // With `format`, the answer is JSON the schema allows (src/json_grammar.hpp): each token is drawn only
    // from those that keep it so (the thinking is free), and the reply ends as soon as the value can go no
    // further, without waiting for the end token. Cut off by maxTokens, it is unfinished.
    AssistantReply reply(const std::vector<ChatMessage> &messages, const ChatOptions &options, Sampler &sampler,
        int maxTokens, const std::function<bool(std::string_view text, bool isThinking)> &onText, Stats *stats = nullptr,
        const JsonSchema *format = nullptr);

    void reset(); // forget the engine's sequence

private:
    Lfm3Engine &engine_;
    const Tokenizer &tokenizer_;
    std::vector<int32_t> eos_;
    int32_t thinkStart_, thinkEnd_;
    std::vector<int32_t> sequence_; // the tokens the engine has processed, in order
    Lfm3Engine::Checkpoint checkpoint_;
};

// The length of the longest prefix of `bytes` that does not end inside a UTF-8 sequence.
size_t completeUtf8(std::string_view bytes);

} // namespace pi
