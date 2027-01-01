// src/models/inkling2/meta.hpp - what the file's metadata says about the model: free of the runtime, so a CPU test can
// check it without linking the model.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/mf45_inkling2_dflash2_dspark_host_planning.hpp"  // MF45: the Inkling2 dflash2/dspark host planning + effective metadata in pure Blood
#include "basalt/model/adapter.hpp"

#include <string>

namespace basalt::models::inkling2 {

inline constexpr const char* kArch = "inkling2";

inline uint64_t key_u(const GgufFile& g, const char* suffix) {
    const MetaValue* v = g.get(std::string(kArch) + "." + suffix);
    return v ? v->u : 0;
}

inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != kArch) return "architecture is '" + arch->s + "', this adapter requires '" + kArch + "'";
    // MF45: the validate_meta in pure Blood under BLOOD_MF45_INKLING2_DFLASH2_DSPARK_HOST_PLANNING (mode 5): arch_ok &&
    // keys_nonzero -> 1 (ok); else 0. When blood Ok, the blood validate is used (pure Blood output actually consumed); else
    // stock.
    bool keys_nonzero = true;
    for (const char* k : {"block_count", "embedding_length", "expert_count", "expert_used_count", "expert_feed_forward_length",
                          "loop.start", "loop.end", "loop.count", "attention.sliding_window"})
        if (key_u(g, k) == 0) keys_nonzero = false;
    bool meta_ok = keys_nonzero;
#ifdef BLOOD_MF45_INKLING2_DFLASH2_DSPARK_HOST_PLANNING
    if (basalt::core::mf45::blood_mf45_enabled()) {
        auto v = basalt::core::mf45::blood_validate_meta_arch((uint64_t) 1, (uint64_t) (keys_nonzero ? 1 : 0));
        if (basalt::core::mf45::last_status() == basalt::core::mf45::Mf45Status::Ok)
            meta_ok = v != 0;
    }
#endif
    if (!meta_ok) {
        for (const char* k : {"block_count", "embedding_length", "expert_count", "expert_used_count", "expert_feed_forward_length",
                              "loop.start", "loop.end", "loop.count", "attention.sliding_window"})
            if (key_u(g, k) == 0) return std::string("missing or zero ") + kArch + "." + k;
    }
    return {};
}

inline model::ModelDesc describe_meta(const GgufFile& g) {
    model::ModelDesc d;
    d.arch = kArch;
    d.n_layers = (int64_t) key_u(g, "block_count");
    d.n_embd = (int64_t) key_u(g, "embedding_length");
    d.n_expert = (int64_t) key_u(g, "expert_count");
    d.n_expert_used = (int64_t) key_u(g, "expert_used_count");
    d.n_ff_exp = (int64_t) key_u(g, "expert_feed_forward_length");
    d.context_length = (int64_t) key_u(g, "context_length");
    // MF45: the describe_meta n_vocab in pure Blood under BLOOD_MF45_INKLING2_DFLASH2_DSPARK_HOST_PLANNING (mode 6):
    // has_tokens -> n_vocab; else 0. When blood Ok, the blood n_vocab is used (pure Blood output actually consumed); else
    // stock.
    const MetaValue* t = g.get("tokenizer.ggml.tokens");
    int64_t nv = t ? (int64_t) t->count : 0;
#ifdef BLOOD_MF45_INKLING2_DFLASH2_DSPARK_HOST_PLANNING
    if (basalt::core::mf45::blood_mf45_enabled()) {
        auto v = basalt::core::mf45::blood_describe_meta_n_vocab((uint64_t) (t ? 1 : 0), (uint64_t) nv);
        if (basalt::core::mf45::last_status() == basalt::core::mf45::Mf45Status::Ok)
            nv = (int64_t) v;
    }
#endif
    d.n_vocab = nv;
    return d;
}

}  // namespace basalt::models::inkling2
