// src/models/qwen35/block_meta.cpp - the pack's DFlash 2 block drafter's shape (qwen35.dflash.* metadata).
#include "models/qwen35/loaded.hpp"
#include "basalt/core/mf43_qwen35_block_drafter_meta.hpp"  // MF43: the Qwen3.5 DFlash 2 block drafter's shape metadata in pure Blood

namespace basalt::models::qwen35 {

bool block_meta(const GgufFile& gg, dense::BlockDrafter& d, int H, int n_layers, std::string& err) {
    const auto u = [&](const char* k) { const MetaValue* v = gg.get(std::string("qwen35.dflash.") + k); return v ? (int) v->u : 0; };
    const auto f = [&](const char* k) { const MetaValue* v = gg.get(std::string("qwen35.dflash.") + k); return v ? (float) v->num() : 0.0f; };
    d.block = u("block_size");
    d.mask_id = u("mask_token_id");
    d.conv_group = u("conv_group");
    d.rank = u("selector_rank");
    d.top_k = u("selector_top_k");
    d.window = u("sliding_window");
    d.n_head = u("attention.head_count");
    d.n_kv = u("attention.head_count_kv");
    d.head_dim = u("attention.key_length");
    d.theta = f("rope.freq_base");
    d.eps = f("attention.layer_norm_rms_epsilon");
    const int n_blocks = u("block_count");
    d.target_layers.clear();
    if (const MetaValue* t = gg.get("qwen35.dflash.target_layers"))
        for (const MetaValue& x : t->items) d.target_layers.push_back((int) x.u);
    // MF43: the targets_ok in pure Blood under BLOOD_MF43_QWEN35_BLOCK_DRAFTER_META (mode 0): !target_layers_empty &&
    // all_targets_in_range -> 1 (ok); else 0. When blood Ok, the blood result is used (pure Blood output actually consumed);
    // else stock.
    bool all_targets_in_range = !d.target_layers.empty();
    for (int tl : d.target_layers) all_targets_in_range = all_targets_in_range && tl >= 0 && tl < n_layers;
    bool targets_ok = all_targets_in_range;
#if defined(BLOOD_MF43_QWEN35_BLOCK_DRAFTER_META) && BLOOD_MF43_QWEN35_BLOCK_DRAFTER_META
    if (basalt::core::mf43::blood_mf43_enabled()) {
        auto v = basalt::core::mf43::blood_block_meta_targets_ok((uint64_t) (d.target_layers.empty() ? 1 : 0), (uint64_t) (all_targets_in_range ? 1 : 0));
        if (basalt::core::mf43::last_status() == basalt::core::mf43::Mf43Status::Ok)
            targets_ok = v != 0;
    }
#endif
    const int ck = u("conv_kernel");
    // MF43: the conv_ok in pure Blood under BLOOD_MF43_QWEN35_BLOCK_DRAFTER_META (mode 1): (ck == 0 && conv_group == 0) ||
    // (ck == 2 && conv_group > 0 && H % conv_group == 0) -> 1 (ok); else 0. When blood Ok, the blood result is used (pure
    // Blood output actually consumed); else stock.
    bool conv_ok = (ck == 0 && d.conv_group == 0) || (ck == 2 && d.conv_group > 0 && H % d.conv_group == 0);
#if defined(BLOOD_MF43_QWEN35_BLOCK_DRAFTER_META) && BLOOD_MF43_QWEN35_BLOCK_DRAFTER_META
    if (basalt::core::mf43::blood_mf43_enabled()) {
        auto v = basalt::core::mf43::blood_block_meta_conv_ok((int64_t) ck, (int64_t) d.conv_group, (int64_t) H);
        if (basalt::core::mf43::last_status() == basalt::core::mf43::Mf43Status::Ok)
            conv_ok = v != 0;
    }
#endif
    // Each predicate retains its stock default on failure. A later successful dispatch
    // cannot mask an earlier failure.
    bool bad_block = d.block < 2 || d.block > 16;
    bool bad_nblocks = n_blocks <= 0;
    bool bad_heads = d.n_kv <= 0 || d.n_head <= 0 || d.n_head % d.n_kv != 0 || d.n_head / d.n_kv > 8;
    bool bad_hd = d.head_dim != 128 && d.head_dim != 256;
    bool bad_tkrw = d.top_k <= 0 || d.top_k > 64 || d.rank <= 0 || d.window <= 0;
#if defined(BLOOD_MF43_QWEN35_BLOCK_DRAFTER_META) && BLOOD_MF43_QWEN35_BLOCK_DRAFTER_META
    using namespace basalt::core::mf43;
    if (blood_mf43_enabled()) {
        auto v = blood_block_meta_validate_block(d.block);
        if (last_status() == Mf43Status::Ok) bad_block = v != 0;
        v = blood_block_meta_validate_nblocks(n_blocks);
        if (last_status() == Mf43Status::Ok) bad_nblocks = v != 0;
        v = blood_block_meta_validate_heads(d.n_kv, d.n_head);
        if (last_status() == Mf43Status::Ok) bad_heads = v != 0;
        v = blood_block_meta_validate_head_dim(d.head_dim);
        if (last_status() == Mf43Status::Ok) bad_hd = v != 0;
        v = blood_block_meta_validate_topk_rank_window(d.top_k, d.rank, d.window);
        if (last_status() == Mf43Status::Ok) bad_tkrw = v != 0;
    }
#endif
    const bool fail = bad_block || !targets_ok || !conv_ok || bad_nblocks || bad_heads || bad_hd || bad_tkrw;
    if (fail) {
        err = "qwen35: the pack's block drafter has a shape the engine does not run";
        return false;
    }
    d.layers.clear();
    for (int l = 0; l < n_blocks; ++l) d.layers.emplace_back();
    d.present = true;
    return true;
}

}  // namespace basalt::models::qwen35
