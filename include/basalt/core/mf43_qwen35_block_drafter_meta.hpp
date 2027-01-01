#pragma once
// MF43: the Qwen3.5 DFlash 2 block drafter's shape metadata in pure Blood (blood_m193.dll mf43_qwen35_block_drafter_meta_v2),
// consumed by the stock qwen35 block_meta.cpp (block_meta) under BLOOD_MF43_QWEN35_BLOCK_DRAFTER_META=1. Blood is the
// decision-maker for the Qwen3.5 block drafter's shape metadata (BEYOND MF11's Qwen3.5 loaded.cpp device bytes / split free +
// memory_plan.cpp per-layer session bytes / MoE layer bytes / plan_load's need / per-layer copies). The block drafter's shape
// metadata (the targets_ok: the target layers validation; the conv_ok: the conv kernel validation; the block validate:
// d.block < 2 || d.block > 16; the n_blocks validate: n_blocks <= 0; the heads validate: n_kv <= 0 || n_head <= 0 || n_head %
// n_kv != 0 || n_head / n_kv > 8; the head_dim validate: head_dim != 128 && head_dim != 256; the topk_rank_window validate:
// top_k <= 0 || top_k > 64 || rank <= 0 || window <= 0); C keeps the actual GGUF meta reading (the gg.get / the MetaValue /
// the target_layers / the conv_kernel / the block_size / the mask_token_id / the selector_rank / the selector_top_k / the
// sliding_window / the attention.head_count / the attention.head_count_kv / the attention.key_length / the rope.freq_base /
// the attention.layer_norm_rms_epsilon / the block_count). This is the Qwen3.5 block drafter's shape metadata (BEYOND MF11).
// Pure Blood output actually consumed (the blood result is used when Ok; else stock). Legal varied sentinel + mixed failure
// Source provenance comment omitted.
// BLOOD_MF43_QWEN35_BLOCK_DRAFTER_META ON + runtime env OFF keeps the full stock formula; a missing DLL or a Blood error
// falls back to stock (safe).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf43 {

/// True when BLOOD_MF43_QWEN35_BLOCK_DRAFTER_META=1. Default off keeps the stock Qwen3.5 block drafter's shape metadata.
bool blood_mf43_enabled();

/// The typed run status of the last mf43_qwen35_block_drafter_meta call (M281 pattern): Ok on a clean Blood result; DllFail /
/// BloodErr / Truncated / Exc / Unsupported mean "fall back to stock". Unsupported (rc = 2) is the typed fallback for a
/// decision the Blood cannot make exactly -- it falls back to stock and, unlike Ok, is NOT counted as success by call_count.
enum class Mf43Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported, Disabled, ThreadFail, Trap, BadResult };
Mf43Status last_status();
uint64_t call_count();

/// block_meta.cpp:24-25 targets_ok: !target_layers_empty && all_targets_in_range -> 1 (ok); else 0 (the target layers
/// validation; all_targets_in_range = every tl >= 0 && tl < n_layers).
uint64_t blood_block_meta_targets_ok(uint64_t target_layers_empty, uint64_t all_targets_in_range);

/// block_meta.cpp:26-27 conv_ok: (ck == 0 && conv_group == 0) || (ck == 2 && conv_group > 0 && H % conv_group == 0) -> 1 (ok);
/// else 0 (the conv kernel validation).
uint64_t blood_block_meta_conv_ok(int64_t ck, int64_t conv_group, int64_t H);

/// block_meta.cpp:28 block validate: block < 2 || block > 16 -> 1 (fail); else 0 (pass).
uint64_t blood_block_meta_validate_block(int64_t block);

/// block_meta.cpp:28 n_blocks validate: n_blocks <= 0 -> 1 (fail); else 0 (pass).
uint64_t blood_block_meta_validate_nblocks(int64_t n_blocks);

/// block_meta.cpp:29 heads validate: n_kv <= 0 || n_head <= 0 || n_head % n_kv != 0 || n_head / n_kv > 8 -> 1 (fail); else 0
/// (pass).
uint64_t blood_block_meta_validate_heads(int64_t n_kv, int64_t n_head);

/// block_meta.cpp:30 head_dim validate: head_dim != 128 && head_dim != 256 -> 1 (fail); else 0 (pass).
uint64_t blood_block_meta_validate_head_dim(int64_t head_dim);

/// block_meta.cpp:30-31 topk_rank_window validate: top_k <= 0 || top_k > 64 || rank <= 0 || window <= 0 -> 1 (fail); else 0
/// (pass).
uint64_t blood_block_meta_validate_topk_rank_window(int64_t top_k, int64_t rank, int64_t window);

}  // namespace basalt::core::mf43
