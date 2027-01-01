#pragma once

#include "generic_draft_window.hpp"
#include "basalt/artifact/gguf_reader.hpp"

namespace basalt::bridge::generic_draft {

// Presence and integer bounds only; no tensor data read. Native load still
// validates actual geometry, formats and complete pack compatibility.
template<class Metadata>
int pack_capacity(const Metadata& g, const std::string& arch) {
    const auto positive = [&](const char* name, uint64_t limit) -> int {
        const auto* v = g.get(name);
        // BASALTMF's virtual view uses U64/I64 for JSON integers. Refuse
        // floats, strings, bools and out-of-range/negative counts.
        if (!v || (v->type != basalt::MetaType::U64 && v->type != basalt::MetaType::U32 &&
                   v->type != basalt::MetaType::I64 && v->type != basalt::MetaType::I32) ||
            v->u == 0 || v->u > limit) return 0;
        return (int) v->u;
    };
    if (arch == "gemma4") {
        const int layers = positive("gemma4.assistant.block_count", 16);
        const int drafts = positive("gemma4.assistant.draft_tokens", kMaxDrafts);
        if (!layers || !drafts || !positive("gemma4.assistant.embedding_length", 1 << 16) ||
            !positive("gemma4.assistant.feed_forward_length", 1 << 19) ||
            !positive("gemma4.assistant.attention.head_count", 256)) return 0;
        const auto* swa = g.get("gemma4.assistant.attention.sliding_window_pattern");
        if (!swa || swa->type != basalt::MetaType::ARRAY || swa->items.size() != (size_t) layers ||
            !std::all_of(swa->items.begin(), swa->items.end(), [](const auto& v) { return v.type == basalt::MetaType::BOOL; }))
            return 0;
        for (const char* n : {"assistant.pre_proj.weight", "assistant.post_proj.weight", "assistant.head.weight",
                              "assistant.output_norm.weight"})
            if (!g.find(n)) return 0;
        for (int layer = 0; layer < layers; ++layer) {
            const std::string base = "assistant.blk." + std::to_string(layer) + ".";
            for (const char* n : {"attn_q.weight", "attn_output.weight", "ffn_gate.weight", "ffn_up.weight",
                                  "ffn_down.weight", "attn_norm.weight", "attn_q_norm.weight",
                                  "post_attention_norm.weight", "ffn_norm.weight", "post_ffw_norm.weight", "layer_scalar"})
                if (!g.find(base + n)) return 0;
        }
        return drafts;
    }
    if (arch == "mistral5") {
        if (positive("mistral5.nextn_predict_layers", 1) != 1) return 0;
        const int drafts = positive("mistral5.nextn_depth", kMaxDrafts);
        for (const char* n : {"enorm", "hnorm", "norm", "attn_norm", "ffn_norm", "eh_proj",
                              "attn_qkv", "attn_out", "idx_q", "idx_kw", "idx_q_norm", "idx_q_norm_b",
                              "idx_k_norm", "idx_k_norm_b", "moe_norm", "moe_router_bias", "moe_lat_norm",
                              "moe_router", "moe_lat_down", "moe_lat_up", "shexp_up", "shexp_down"})
            if (!g.find(std::string("mtp.") + n)) return 0;
        return drafts;
    }
    return 0;
}

}  // namespace basalt::bridge::generic_draft
