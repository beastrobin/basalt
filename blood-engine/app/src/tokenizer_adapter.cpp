// Adapt the pinned Basalt BPE tokenizer without giving it a file or GPU handle.
#include "basalt/program/qwen_forms.hpp"
#include "basalt/program/tokenizer.hpp"
#include "pretok_cased.hpp"
#include <cstring>
#include <memory>
#include <string_view>
#include <vector>

using basalt::program::Tokenizer;

extern "C" uint64_t bb_qwen_tok_new(const char *vocab, size_t vocab_len,
                                    const char *merges, size_t merges_len,
                                    const char *types, size_t types_len) {
    if (!vocab || !merges || !types || !vocab_len || !merges_len || !types_len ||
        vocab_len > 16u*1024*1024 || merges_len > 16u*1024*1024 || types_len > 2u*1024*1024) return 0;
    try {
        auto tok = std::make_unique<Tokenizer>();
        tok->set_pretokenize(basalt::program::tokenizer::pretok_qwen35);
        tok->set_ignore_merges(true);
        std::string err;
        if (!tok->load({vocab, vocab_len}, {merges, merges_len}, {types, types_len}, err) ||
            tok->vocab_size() != 248320) return 0;
        return (uint64_t)(uintptr_t)tok.release();
    } catch (...) { return 0; }
}

extern "C" int32_t bb_qwen_tok_encode(uint64_t id, const char *text, size_t size,
                                       uint32_t *out, size_t capacity) {
    if (!id || !text || !out || !size || size > 8192 || !capacity || capacity > 2048) return -1;
    auto *tok = reinterpret_cast<Tokenizer *>(uintptr_t(id));
    try {
        std::vector<int32_t> tokens;
        std::string err;
        // The API accepts plain completion prompts. Reserved literals stay text.
        if (!tok->encode({text, size}, false, {{0, size}}, {}, tokens, err) ||
            tokens.empty() || tokens.size() > capacity) return -2;
        for (size_t i = 0; i < tokens.size(); ++i) {
            if (tokens[i] < 0 || (size_t)tokens[i] >= tok->vocab_size()) return -2;
            out[i] = (uint32_t)tokens[i];
        }
        return (int32_t)tokens.size();
    } catch (...) { return -3; }
}

// M85: the chat-protocol encode.  Identical to bb_qwen_tok_encode except
// parse_special=true AND an empty plain-span set: the completion path marks the whole
// text plain ("reserved literals stay text"), which makes encode() treat every
// special literal as ordinary text; the chat path must let the Qwen4 protocol
// literals (<|im_start|>, <|im_end|>, <think>, ...) encode as their special token
// ids exactly like the production serve path.  The completion-path export above
// stays verbatim.
extern "C" int32_t bb_qwen_tok_encode_chat(uint64_t id, const char *text, size_t size,
                                           uint32_t *out, size_t capacity) {
    if (!id || !text || !out || !size || size > 8192 || !capacity || capacity > 2048) return -1;
    auto *tok = reinterpret_cast<Tokenizer *>(uintptr_t(id));
    try {
        std::vector<int32_t> tokens;
        std::string err;
        if (!tok->encode({text, size}, true, {}, {}, tokens, err) ||
            tokens.empty() || tokens.size() > capacity) return -2;
        for (size_t i = 0; i < tokens.size(); ++i) {
            if (tokens[i] < 0 || (size_t)tokens[i] >= tok->vocab_size()) return -2;
            out[i] = (uint32_t)tokens[i];
        }
        return (int32_t)tokens.size();
    } catch (...) { return -3; }
}

extern "C" int32_t bb_qwen_tok_decode(uint64_t id, const uint32_t *tokens, size_t count,
                                       char *out, size_t capacity) {
    if (!id || !tokens || !out || !count || count > 2048 || !capacity || capacity > 1024u*1024) return -1;
    const auto *tok = reinterpret_cast<const Tokenizer *>(uintptr_t(id));
    size_t at = 0;
    for (size_t i = 0; i < count; ++i) {
        if (tokens[i] >= tok->vocab_size()) return -2;
        if (tok->is_special((int32_t)tokens[i])) continue;
        const auto& piece = tok->token_bytes((int32_t)tokens[i]);
        if (piece.size() > capacity - at) return -2;
        memcpy(out + at, piece.data(), piece.size());
        at += piece.size();
    }
    return (int32_t)at;
}

extern "C" void bb_qwen_tok_free(uint64_t id) {
    delete reinterpret_cast<Tokenizer *>(uintptr_t(id));
}

// ---- M105: the Muse Glimmer o200k tokenizer -------------------------------------------------
// The pack's own tables (tokenizer/vocab.json, merges.txt, token_type.json), the GPT4O/o200k cased
// pretokenizer the release's tokenizer.json names (pretok_cased with contractions on and the digit-group
// option off - exactly the pack's pre_patterns, `\p{N}{1,3}`), and ignore_merges (a piece that is a
// vocabulary entry is that one token). The stock serve encodes the rendered chat prompt with
// parse_special=True in one encode; bb_muse_tok_encode mirrors that single encode. Decode spells every
// token - the framing specials (<|begin_of_text|>, <|start|>, <|message|>, <|eom|>, <|eot|>) come back as
// their literal text, which is what the reply parser reads.
namespace {
void pretok_museglimmer(const char *text, size_t size, std::vector<size_t> &ends) {
    basalt::program::tokenizer::pretok_cased(text, size, ends, {true, false});
}
}  // namespace

extern "C" uint64_t bb_muse_tok_new(const char *vocab, size_t vocab_len,
                                    const char *merges, size_t merges_len,
                                    const char *types, size_t types_len) {
    if (!vocab || !merges || !types || !vocab_len || !merges_len || !types_len ||
        vocab_len > 16u*1024*1024 || merges_len > 16u*1024*1024 || types_len > 2u*1024*1024) return 0;
    try {
        auto tok = std::make_unique<Tokenizer>();
        tok->set_pretokenize(pretok_museglimmer);
        tok->set_ignore_merges(true);
        std::string err;
        if (!tok->load({vocab, vocab_len}, {merges, merges_len}, {types, types_len}, err)) return 0;
        return (uint64_t)(uintptr_t)tok.release();
    } catch (...) { return 0; }
}

extern "C" int32_t bb_muse_tok_encode(uint64_t id, const char *text, size_t size,
                                      uint32_t *out, size_t capacity) {
    if (!id || !text || !out || !size || size > 262144 || !capacity || capacity > 262144) return -1;
    auto *tok = reinterpret_cast<Tokenizer *>(uintptr_t(id));
    try {
        std::vector<int32_t> tokens;
        std::string err;
        // one encode of the whole rendered prompt, parse_special=True (the stock serve's form): the
        // framing specials become their single ids; the escaped content (< | ...) is ordinary text.
        if (!tok->encode({text, size}, true, {}, {}, tokens, err) || tokens.empty() || tokens.size() > capacity) return -2;
        for (size_t i = 0; i < tokens.size(); ++i) {
            if (tokens[i] < 0 || (size_t)tokens[i] >= tok->vocab_size()) return -2;
            out[i] = (uint32_t)tokens[i];
        }
        return (int32_t)tokens.size();
    } catch (...) { return -3; }
}

extern "C" int32_t bb_muse_tok_decode(uint64_t id, const uint32_t *tokens, size_t count,
                                      char *out, size_t capacity) {
    if (!id || !tokens || !out || !count || count > 8192 || !capacity || capacity > 1024u*1024) return -1;
    const auto *tok = reinterpret_cast<const Tokenizer *>(uintptr_t(id));
    size_t at = 0;
    for (size_t i = 0; i < count; ++i) {
        if (tokens[i] >= tok->vocab_size()) return -2;
        const auto &piece = tok->token_bytes((int32_t)tokens[i]);
        if (piece.size() > capacity - at) return -2;
        memcpy(out + at, piece.data(), piece.size());
        at += piece.size();
    }
    return (int32_t)at;
}

extern "C" void bb_muse_tok_free(uint64_t id) {
    delete reinterpret_cast<Tokenizer *>(uintptr_t(id));
}
