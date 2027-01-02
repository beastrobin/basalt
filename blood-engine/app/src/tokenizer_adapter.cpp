// Adapt the current committed Basalt BPE tokenizer without giving it a file or GPU handle.
#include "basalt/program/qwen_forms.hpp"
#include "basalt/program/glm_forms.hpp"
#include "glm_template_literal.hpp"
#include "flash_template_literal.hpp"
#include "basalt/core/flashnext_profile.hpp"
#include "basalt/program/tokenizer.hpp"
#include "pretok_cased.hpp"
#include "unicode_flags.hpp"
#include "models/deepseek41/adapter.hpp"
#include "basalt/core/ds41_profile.hpp"
#include "basalt/core/m316_blood_merge_table.hpp"
#include "basalt/core/m317_blood_vocab_unspell.hpp"
#include "basalt/core/m324_blood_merges_parse.hpp"
#include <cstdio>
#include <cstdlib>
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
        const char* trace = std::getenv("BLOOD_B2_LOADER_TRACE");
        if (trace && std::strcmp(trace, "1") == 0) {
            using namespace basalt::core;
            std::fprintf(stderr, "b2 frontend tokenizer m316=%llu m317=%llu m324=%llu\n",
                (unsigned long long)m316::m316_calls(),
                (unsigned long long)m317::m317_calls(),
                (unsigned long long)m324::m324_calls());
            std::fflush(stderr);
        }
        return (uint64_t)(uintptr_t)tok.release();
    } catch (...) { return 0; }
}

extern "C" int32_t bb_qwen_tok_encode(uint64_t id, const char *text, size_t size,
                                       uint32_t *out, size_t capacity) {
    if (!id || !text || !out || !size || size > 1048576 || !capacity || capacity > 262144) return -1;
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
    if (!id || !text || !out || !size || size > 1048576 || !capacity || capacity > 262144) return -1;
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
                                       char *out, size_t capacity, int32_t preserve_tool_delims) {
    if (!id || !tokens || !out || !count || count > 65536 || !capacity || capacity > 64u*1024*1024) return -1;
    const auto *tok = reinterpret_cast<const Tokenizer *>(uintptr_t(id));
    size_t at = 0;
    for (size_t i = 0; i < count; ++i) {
        if (tokens[i] >= tok->vocab_size()) return -2;
        const auto& piece = tok->token_bytes((int32_t)tokens[i]);
        if (tok->is_special((int32_t)tokens[i])) {
            // M124: the tool-call boundary specials (the <tool_call> / </tool_call> literals) must
            // survive decode on a tool request - the reply parser reads them as the call envelope.
            // They are identified by their own vocab literal (the GPT-2 byte alphabet is undone at
            // load, so the piece is the raw "<tool_call>" / "</tool_call>"), not a hardcoded id, so
            // a pack variant that numbers them differently still works. Every other special
            // (think / im_end / endoftext / bos) stays suppressed exactly as before.
            if (!preserve_tool_delims || (piece != "<tool_call>" && piece != "</tool_call>")) continue;
        }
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

// Raw family utilities: unlike the chat encoder, use the caller's CONTROL
// flag. USER_DEFINED tokens remain recognized by the stock tokenizer.
extern "C" int32_t bb_family_tok_encode(uint64_t id, const char *text, size_t size,
                                        uint32_t special, uint32_t *out, size_t capacity) {
    if (!id || !text || !out || !size || size > 8192 || special > 1 || !capacity || capacity > 8192) return -1;
    auto *tok = reinterpret_cast<Tokenizer *>(uintptr_t(id));
    try {
        std::vector<int32_t> tokens;
        std::string err;
        if (!tok->encode({text, size}, special != 0, {}, {}, tokens, err) || tokens.size() > capacity) return -2;
        for (auto t : tokens) if (t < 0 || (size_t)t >= tok->vocab_size()) return -2;
        for (size_t i=0;i<tokens.size();++i) out[i]=(uint32_t)tokens[i];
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

// M107: Gemma4. The checkpoint's tokenizer has no pre-tokenizer (its split on spaces runs after the
// normalizer has replaced them): a span between special tokens is one piece. SentencePiece BPE with
// byte fallback, merges applied (the pack's tokenizer.json declares pre="gemma4").
static void pretok_gemma4(const char *, size_t size, std::vector<size_t> &ends) {
    ends.clear();
    if (size > 0) ends.push_back(size);
}

extern "C" uint64_t bb_gemma_tok_new(const char *vocab, size_t vocab_len,
                                     const char *merges, size_t merges_len,
                                     const char *types, size_t types_len) {
    if (!vocab || !merges || !types || !vocab_len || !merges_len || !types_len ||
        vocab_len > 16u*1024*1024 || merges_len > 16u*1024*1024 || types_len > 2u*1024*1024) return 0;
    try {
        auto tok = std::make_unique<Tokenizer>();
        tok->set_pretokenize(pretok_gemma4);
        tok->set_sentencepiece(true);
        std::string err;
        if (!tok->load({vocab, vocab_len}, {merges, merges_len}, {types, types_len}, err)) return 0;
        return (uint64_t)(uintptr_t)tok.release();
    } catch (...) { return 0; }
}

extern "C" int32_t bb_gemma_tok_encode(uint64_t id, const char *text, size_t size,
                                       uint32_t *out, size_t capacity) {
    if (!id || !text || !out || !size || size > 262144 || !capacity || capacity > 262144) return -1;
    auto *tok = reinterpret_cast<Tokenizer *>(uintptr_t(id));
    try {
        std::vector<int32_t> tokens;
        std::string err;
        // one encode of the whole rendered prompt, parse_special=True (the stock serve's form): the
        // framing specials (<bos>, <|turn>, <turn|>, <|think|>, <|channel>, <channel|>) become their single ids.
        if (!tok->encode({text, size}, true, {}, {}, tokens, err) || tokens.empty() || tokens.size() > capacity) return -2;
        for (size_t i = 0; i < tokens.size(); ++i) {
            if (tokens[i] < 0 || (size_t)tokens[i] >= tok->vocab_size()) return -2;
            out[i] = (uint32_t)tokens[i];
        }
        return (int32_t)tokens.size();
    } catch (...) { return -3; }
}

extern "C" int32_t bb_gemma_tok_decode(uint64_t id, const uint32_t *tokens, size_t count,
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

extern "C" void bb_gemma_tok_free(uint64_t id) {
    delete reinterpret_cast<Tokenizer *>(uintptr_t(id));
}

// ---- M111: Mistral5 (the release's Tekken v15 instruct tokenizer). The pack's tokenizer.json names
// pre="mistral5" (model gpt2, vocab 262144, ignore_merges): the cased letter runs WITHOUT contractions and
// the digits in groups of three from the run's end - pretok_cased {false, true}, exactly the stock adapter's
// pretok_mistral5 (models/mistral5/adapter.cpp). A piece that is a vocabulary entry is that one token
// (ignore_merges). The stock serve tokenizes each rendered segment on its own: the template's control
// literals (<s>, [INST], [/INST], [SYSTEM_PROMPT], [/SYSTEM_PROMPT], [MODEL_SETTINGS], [/MODEL_SETTINGS],
// [THINK], [/THINK], [TOOL_CALLS], [ARGS], [TOOL_RESULTS], [/TOOL_RESULTS], [AVAILABLE_TOOLS],
// [/AVAILABLE_TOOLS], </s>, [IMG]) through parse_special, the message text plain (a control literal inside
// it stays text). bb_mistral_tok_encode is the plain completion encode (data segments), bb_mistral_tok_
// encode_chat the parse_special encode (control segments); decode spells every token - the framing
// specials come back as their literal text, which is what the reply parser reads.
namespace {
void pretok_mistral5(const char *text, size_t size, std::vector<size_t> &ends) {
    basalt::program::tokenizer::pretok_cased(text, size, ends, {false, true});
}
}  // namespace

extern "C" uint64_t bb_mistral_tok_new(const char *vocab, size_t vocab_len,
                                       const char *merges, size_t merges_len,
                                       const char *types, size_t types_len) {
    if (!vocab || !merges || !types || !vocab_len || !merges_len || !types_len ||
        vocab_len > 16u*1024*1024 || merges_len > 16u*1024*1024 || types_len > 2u*1024*1024) return 0;
    try {
        auto tok = std::make_unique<Tokenizer>();
        tok->set_pretokenize(pretok_mistral5);
        tok->set_ignore_merges(true);
        std::string err;
        if (!tok->load({vocab, vocab_len}, {merges, merges_len}, {types, types_len}, err)) return 0;
        return (uint64_t)(uintptr_t)tok.release();
    } catch (...) { return 0; }
}

extern "C" int32_t bb_mistral_tok_encode(uint64_t id, const char *text, size_t size,
                                         uint32_t *out, size_t capacity) {
    if (!id || !text || !out || !size || size > 65536 || !capacity || capacity > 65536) return -1;
    auto *tok = reinterpret_cast<Tokenizer *>(uintptr_t(id));
    try {
        std::vector<int32_t> tokens;
        std::string err;
        // a data segment: the whole text plain (parse_special=false), so a control literal inside the
        // message text stays text exactly as the instruct tokenizer encodes it.
        if (!tok->encode({text, size}, false, {{0, size}}, {}, tokens, err) ||
            tokens.empty() || tokens.size() > capacity) return -2;
        for (size_t i = 0; i < tokens.size(); ++i) {
            if (tokens[i] < 0 || (size_t)tokens[i] >= tok->vocab_size()) return -2;
            out[i] = (uint32_t)tokens[i];
        }
        return (int32_t)tokens.size();
    } catch (...) { return -3; }
}

extern "C" int32_t bb_mistral_tok_encode_chat(uint64_t id, const char *text, size_t size,
                                              uint32_t *out, size_t capacity) {
    if (!id || !text || !out || !size || size > 65536 || !capacity || capacity > 65536) return -1;
    auto *tok = reinterpret_cast<Tokenizer *>(uintptr_t(id));
    try {
        std::vector<int32_t> tokens;
        std::string err;
        // a control segment: parse_special=true, so the template's framing literals become their single
        // special ids exactly like the stock serve encodes them.
        if (!tok->encode({text, size}, true, {}, {}, tokens, err) ||
            tokens.empty() || tokens.size() > capacity) return -2;
        for (size_t i = 0; i < tokens.size(); ++i) {
            if (tokens[i] < 0 || (size_t)tokens[i] >= tok->vocab_size()) return -2;
            out[i] = (uint32_t)tokens[i];
        }
        return (int32_t)tokens.size();
    } catch (...) { return -3; }
}

extern "C" int32_t bb_mistral_tok_decode(uint64_t id, const uint32_t *tokens, size_t count,
                                         char *out, size_t capacity) {
    if (!id || !tokens || !out || !count || count > 8192 || !capacity || capacity > 1024u*1024) return -1;
    const auto *tok = reinterpret_cast<const Tokenizer *>(uintptr_t(id));
    size_t at = 0;
    // spell every token - the framing specials ([THINK], [/THINK], </s>, [TOOL_CALLS], ...) come back as
    // their literal text, which is what the reply parser reads (no is_special skip).
    for (size_t i = 0; i < count; ++i) {
        if (tokens[i] >= tok->vocab_size()) return -2;
        const auto &piece = tok->token_bytes((int32_t)tokens[i]);
        if (piece.size() > capacity - at) return -2;
        memcpy(out + at, piece.data(), piece.size());
        at += piece.size();
    }
    return (int32_t)at;
}

extern "C" void bb_mistral_tok_free(uint64_t id) {
    delete reinterpret_cast<Tokenizer *>(uintptr_t(id));
}

// Stock utility decode keeps every token byte, unlike generation decode above.
// This compatibility shim is only used by the existing C++ tokenizer fallback.
extern "C" int32_t bb_qwen_tok_decode_raw(uint64_t id, const uint32_t *tokens, size_t count,
                                           char *out, size_t capacity) {
    if (!id || !tokens || !out || !count || count > 8192 || !capacity || capacity > 1048576) return -1;
    const auto *tok = reinterpret_cast<const Tokenizer *>(uintptr_t(id));
    size_t at = 0;
    try {
        for (size_t i = 0; i < count; ++i) {
            if (tokens[i] >= tok->vocab_size()) return -2;
            const auto& piece = tok->token_bytes((int32_t)tokens[i]);
            if (piece.size() > capacity - at) return -2;
            if (!piece.empty()) memcpy(out + at, piece.data(), piece.size());
            at += piece.size();
        }
        return (int32_t)at;
    } catch (...) { return -3; }
}

// GLM text-only frontend: use the original adapter's BPE profile and stock control vocabulary.
// Unknown template/profile refuses before engine opening. The reference is the tracked stock fixture.
extern "C" int32_t bb_glm_template_supported(const char* p, size_t n) {
    if (!p || n > 65536) return 0;
    std::string normalized; normalized.reserve(n);
    for (size_t i=0;i<n;++i) {
        if (p[i]=='\r' && i+1<n && p[i+1]=='\n') continue;
        normalized.push_back(p[i]);
    }
    return normalized == glm_stock_template ? 1 : 0;
}
extern "C" uint64_t bb_glm_tok_new(const char *v, size_t vn, const char *m, size_t mn,
                                    const char *t, size_t tn) {
    if (!v || !m || !t || !vn || !mn || !tn || vn > 16777216 || mn > 16777216 || tn > 2097152) return 0;
    try {
        auto tok=std::make_unique<Tokenizer>(); std::string err;
        tok->set_pretokenize(basalt::program::tokenizer::pretok_glm4);
        tok->set_ignore_merges(true);
        if (!tok->load({v,vn},{m,mn},{t,tn},err)) return 0;
        struct C {const char* s; int id;};
        for (auto c : {C{"<|endoftext|>",154820},C{"<|user|>",154827},C{"<|observation|>",154829},
                       C{"<|assistant|>",154828},C{"<|system|>",-1},C{"[gMASK]",-1},C{"<sop>",-1},
                       C{"<think>",-1},C{"</think>",-1}}) {
            std::vector<int32_t> ids;
            if (!tok->encode(c.s,true,{},{},ids,err) || ids.size()!=1 ||
                (c.id>=0 && ids[0]!=c.id) || !tok->is_special(ids[0])) return 0;
        }
        return (uint64_t)(uintptr_t)tok.release();
    } catch (...) { return 0; }
}
extern "C" int32_t bb_glm_text_safe(uint64_t h,const char* p,size_t n) {
    if (!h || n>16384) return 0;
    if (n==0) return 1;
    if (!p) return 0;
    try {
        auto* tok=reinterpret_cast<Tokenizer*>(uintptr_t(h)); std::string err;
        std::vector<int32_t> ids;
        if (!tok->encode({p,n},true,{},{},ids,err)) return 0;
        // Bounded plain subset: refuse message-embedded control literals rather than guessing marks.
        for(auto i:ids) if(tok->is_special(i)) return 0;
        return 1;
    } catch (...){return 0;}
}

extern "C" uint64_t bb_glm_tok_vocab(uint64_t h) { return h ? reinterpret_cast<Tokenizer*>(uintptr_t(h))->vocab_size() : 0; }

// Flash-Next is not the compact Qwen4 profile. Stock qwen4exp adapter uses
// the same split with merges ENABLED for pre=qwen35. Keep the old constructor.
extern "C" int32_t bb_flash_template_supported(const char* p, size_t n) {
    if (!p || n > 65536) return 0;
    try { std::string s; s.reserve(n);
        for(size_t i=0;i<n;++i) {
            if(p[i]=='\r' && i+1<n && p[i+1]=='\n') continue;
            s.push_back(p[i]);
        }
        return s==flash_stock_template ? 1 : 0;
    } catch(...) {return 0;}
}
extern "C" uint64_t bb_flash_tok_new(const char* v,size_t vn,const char* m,size_t mn,const char* t,size_t tn) {
    if(!v || !m || !t || !vn || !mn || !tn || vn>16777216 || mn>16777216 || tn>2097152) return 0;
    try {
        auto tok=std::make_unique<Tokenizer>(); std::string err;
        tok->set_pretokenize(basalt::program::tokenizer::pretok_qwen35);
        tok->set_ignore_merges(false);
        if(!tok->load({v,vn},{m,mn},{t,tn},err)) return 0;
        std::vector<int32_t> seen;
        for(auto s:{"<|im_start|>","<|im_end|>","<|endoftext|>","<think>","</think>"}) {
            std::vector<int32_t> ids;
            if(!tok->encode(s,true,{},{},ids,err) || ids.size()!=1 || !tok->is_special(ids[0])) return 0;
            for(auto id:seen) if(id==ids[0]) return 0;
            seen.push_back(ids[0]);
        }
        return (uint64_t)(uintptr_t)tok.release();
    } catch(...) {return 0;}
}
extern "C" uint64_t bb_flash_tok_vocab(uint64_t h) {
    return h?reinterpret_cast<Tokenizer*>(uintptr_t(h))->vocab_size():0;
}
extern "C" int32_t bb_flash_text_safe(uint64_t h,const char* p,size_t n) {
    if(!h || n>16384) return 0;
    if(!n) return 1;
    if(!p) return 0;
    try {
        auto* tok=reinterpret_cast<Tokenizer*>(uintptr_t(h));std::string err;std::vector<int32_t> ids;
        if(!tok->encode({p,n},true,{},{},ids,err)) return 0;
        for(auto id:ids) if(tok->is_special(id)) return 0;
        return 1;
    } catch(...) {return 0;}
}
extern "C" int32_t bb_flash_tok_kind(uint64_t h,uint32_t id) {
    if(!h) return -1;
    auto* tok=reinterpret_cast<Tokenizer*>(uintptr_t(h));
    if(id>=tok->vocab_size()) return -1;
    if(!tok->is_special(id)) return 0;
    const auto& s=tok->token_bytes((int32_t)id);
    return s=="<|endoftext|>" || s=="<|im_end|>" ? 1 : -1;
}

extern "C" int32_t bb_flash_profile_part(uint32_t part,const char* bytes,size_t n) {
    return basalt::flash_profile::match(part,bytes,n)?1:0;
}
extern "C" int32_t bb_flash_approval() {
    std::string proof;return basalt::flash_profile::approval(proof)?1:0;
}

// Inkling2 adapter and Muse share the exact stock o200k pretokenizer and
// ignore_merges; reuse this already compiled tokenizer, not Qwen's BPE.
#include "inkling_template_literal.hpp"
extern "C" int32_t bb_inkling_template_supported(const char* text, size_t n) {
    if (!text || n == 0 || n > 65536) return 0;
    // Exact stock bytes, with CRLF checkout normalization only.
    const std::string_view want(kInklingTemplate, sizeof(kInklingTemplate)-1);
    size_t at=0;
    for(size_t i=0;i<n;++i){
        if(text[i]=='\r' && i+1<n && text[i+1]=='\n') continue;
        if(at>=want.size() || text[i]!=want[at++]) return 0;
    }
    return at==want.size();
}
extern "C" int32_t bb_inkling_profile(uint64_t id, uint64_t* out, size_t cap) {
    if(!id || !out || cap!=17) return -1;
    auto* tok=reinterpret_cast<Tokenizer*>(uintptr_t(id));
    constexpr std::string_view marks[]={"<|endoftext|>","<|message_user|>","<|message_model|>","<|message_system|>","<|message_tool|>","<|content_text|>","<|content_image|>","<|content_model_end_sampling|>","<|content_thinking|>","<|end_message|>","<|content_tool_error|>","<|content_xml|>","<|begin_of_text|>","<|content_invoke_tool_json|>","<|content_invoke_tool_text|>","<|unused_200054|>"};
    try{
        uint64_t result[17]={};result[0]=tok->vocab_size();
        if(result[0]<272 || result[0]>262144) return -2;
        for(size_t k=0;k<16;++k){std::vector<int32_t> ids;std::string err;
            if(!tok->encode(marks[k],true,{},{},ids,err)||ids.size()!=1||ids[0]<0||size_t(ids[0])>=tok->vocab_size()||!tok->is_special(ids[0])||tok->token_bytes(ids[0])!=marks[k])return -2;
            for(size_t j=1;j<=k;++j)if(result[j]==uint64_t(ids[0]))return -2;
            result[k+1]=uint64_t(ids[0]);
        }
        memcpy(out,result,sizeof result);return 0;
    }catch(...){return -3;}
}
extern "C" int32_t bb_inkling_text_safe(uint64_t id,const char* text,size_t n){
    if(!id || (!text&&n) || n>16384) return 0;
    if(!n)return 1;
    try{
        auto* tok=reinterpret_cast<Tokenizer*>(uintptr_t(id));std::vector<int32_t> ids;std::string err;
        if(!tok->encode({text,n},true,{},{},ids,err)||ids.empty())return 0;
        for(int32_t t:ids)if(t<0||size_t(t)>=tok->vocab_size()||tok->is_special(t))return 0;
        return 1;
    }catch(...){return 0;}
}
extern "C" int32_t bb_inkling_token_class(uint64_t id,uint64_t tid){
    if(!id)return -1;
    const auto* tok=reinterpret_cast<const Tokenizer*>(uintptr_t(id));
    if(tid>=tok->vocab_size() || tok->token_bytes(int32_t(tid)).empty())return -1;
    return tok->is_special(int32_t(tid))?2:1;
}

#include "basalt/core/inkling_real_profile.hpp"
extern "C" int32_t bb_inkling_profile_part(uint32_t part,const char* bytes,size_t n) {
    return basalt::inkling_profile::match(part,bytes,n)?1:0;
}
extern "C" int32_t bb_inkling_approval() {
    std::string proof;return basalt::inkling_profile::approval(proof)?1:0;
}

// DeepSeek4.1 own stock joyai pre-tokenizer with active ordered merges.
// Only exact single-ID framing controls and metadata BOS/EOS are admitted.
extern "C" uint64_t bb_ds41_tok_new(const char* v,size_t vn,const char* m,size_t mn,
    const char* t,size_t tn,uint32_t bos,uint32_t eos) {
    if(!v||!m||!t||!vn||!mn||!tn||vn>16777216||mn>16777216||tn>2097152||bos>INT32_MAX||eos>INT32_MAX||bos==eos)return 0;
    try {
        std::string err;auto tok=std::make_unique<Tokenizer>();
        tok->set_pretokenize(basalt::models::deepseek41::pretok_joyai);
        tok->set_ignore_merges(false);
        if(!tok->load({v,vn},{m,mn},{t,tn},err)||bos>=tok->vocab_size()||eos>=tok->vocab_size())return 0;
        struct Control {const char* s;int64_t expected;};
        for(auto c:{Control{"<｜begin▁of▁sentence｜>",bos},Control{"<｜end▁of▁sentence｜>",eos},
            Control{"<｜System｜>",-1},Control{"<｜User｜>",-1},Control{"<｜Assistant｜>",-1},
            Control{"<think>",-1},Control{"</think>",-1}}) {
            std::vector<int32_t> ids;
            if(!tok->encode(c.s,true,{},{},ids,err)||ids.size()!=1||!tok->is_special(ids[0])||
               (c.expected>=0&&ids[0]!=c.expected)||tok->token_bytes(ids[0])!=c.s)return 0;
        }
        return (uint64_t)(uintptr_t)tok.release();
    } catch(...) {return 0;}
}
extern "C" uint64_t bb_ds41_tok_vocab(uint64_t h) {return h?reinterpret_cast<Tokenizer*>(uintptr_t(h))->vocab_size():0;}
extern "C" int32_t bb_ds41_text_safe(uint64_t h,const char* b,size_t n) {
    if(!h||n>16384||(!b&&n))return 0;
    if(!n)return 1;
    try {
        auto* tok=reinterpret_cast<Tokenizer*>(uintptr_t(h));std::string err;std::vector<int32_t> ids;
        // Reject raw embedded DSML and any control token rather than accidental prompt framing.
        std::string_view s(b,n);if(s.find("｜DSML｜")!=std::string_view::npos||s.find("<｜deepseek_image｜>")!=std::string_view::npos)return 0;
        if(!tok->encode(s,true,{},{},ids,err))return 0;
        for(auto i:ids)if(tok->is_special(i))return 0;
        return 1;
    }catch(...){return 0;}
}
extern "C" int32_t bb_ds41_tok_kind(uint64_t h,uint32_t id) {
    if(!h)return -1;
    auto* tok=reinterpret_cast<Tokenizer*>(uintptr_t(h));
    if(id>=tok->vocab_size()||tok->token_bytes((int32_t)id).empty())return -1;
    if(!tok->is_special((int32_t)id))return 0;
    return tok->token_bytes((int32_t)id)=="<｜end▁of▁sentence｜>"?1:-1;
}

extern "C" int32_t bb_ds41_profile_part(uint32_t part,const char* bytes,size_t n) {
    return basalt::ds41_profile::match(part,bytes,n)?1:0;
}
extern "C" int32_t bb_ds41_approval() {
    std::string proof;return basalt::ds41_profile::approval(proof)?1:0;
}

// ERNIE5.5 uses the exact stock Right3Direct rule, regular ranked BPE (not Qwen ignore_merges).
namespace {
void pretok_ernie55_frontend(const char* text, size_t size, std::vector<size_t>& ends) {
    basalt::program::tokenizer::pretok_cjk_words(text,size,ends,basalt::program::tokenizer::CjkWordMode::Right3Direct);
}
}
extern "C" uint64_t bb_ernie_tok_new(const char* vocab,size_t nv,const char* merges,size_t nm,
                                     const char* types,size_t nt,uint64_t expected) {
    if(!vocab||!merges||!types||!nv||!nm||!nt||nv>16u*1024*1024||nm>16u*1024*1024||
       nt>2u*1024*1024||expected<256||expected>524288) return 0;
    try {
        auto tok=std::make_unique<Tokenizer>();
        tok->set_pretokenize(pretok_ernie55_frontend);
        tok->set_ignore_merges(false);
        std::string err;
        if(!tok->load({vocab,nv},{merges,nm},{types,nt},err)||tok->vocab_size()!=expected) return 0;
        // Validate real template framing/delivery markers before owning a session.
        const char* markers[]={"<|ERNIE_MASK|>","<|ernie:im_start|>","<|ernie:im_end|>",
            "<ernie:system_setting>","</ernie:system_setting>","<ernie:global_setting>",
            "</ernie:global_setting>","<ernie:think>","</ernie:think>"};
        std::vector<int32_t> seen;
        for(const auto* m:markers) {
            std::vector<int32_t> ids;
            if(!tok->encode(m,true,{}, {},ids,err)||ids.size()!=1||!tok->is_special(ids[0])||
               tok->token_bytes(ids[0])!=m) return 0;
            for(auto prev:seen) if(prev==ids[0]) return 0;
            seen.push_back(ids[0]);
        }
        return (uint64_t)(uintptr_t)tok.release();
    } catch(...) {return 0;}
}
// A quoted pack-specific control must stay plain. This first bounded owner
// refuses such input rather than changing the stock renderer's plain spans.
extern "C" int32_t bb_ernie_tok_plain(uint64_t id,const char* text,size_t size) {
    if(!id||!text||!size||size>8192||std::memchr(text,0,size))return 0;
    try{
        auto* tok=reinterpret_cast<Tokenizer*>(uintptr_t(id));
        std::vector<int32_t> plain,special;std::string err;
        return tok->encode({text,size},false,{{0,size}},{},plain,err)&&
               tok->encode({text,size},true,{}, {},special,err)&&plain==special ? 1:0;
    }catch(...){return 0;}
}
