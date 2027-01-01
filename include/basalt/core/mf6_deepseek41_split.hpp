#pragma once
// MF6: the DeepSeek-V4.1 GPU-mode split / layer-cache planning in pure Blood (blood_m193.dll
// mf6_deepseek41_split), consumed by the stock deepseek41 model_split_plan.cpp (layer_cache_bytes, split_spec) +
// layer_ops.hpp (index_source) under BLOOD_MF6_DEEPSEEK41_SPLIT=1. Blood is the decision-maker for the per-layer
// device cache bytes (the window ring + the compressed caches at positions, long-context wide arithmetic), the
// per-layer split bytes, the index source, the split fixed bytes (the prompt floor + the workspace + the head/card0
// side), the per-MoE expert weight (multi-card wide arithmetic) and the dspark drafter split bytes; C keeps the
// device memory, the CUDA streams and the model state. This is the DeepSeek v4 multi-card / long-context host
// planning, not covered by M265 (the model-side batch integration / prefill) and not the tier rules. Compile macro
// BLOOD_MF6_DEEPSEEK41_SPLIT ON + runtime env OFF keeps the full stock formula; a missing DLL or a Blood error
// falls back to stock (safe).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf6 {

/// True when BLOOD_MF6_DEEPSEEK41_SPLIT=1. Default off keeps the stock deepseek41 split planning.
bool blood_mf6_enabled();

/// The typed run status of the last mf6_deepseek41_split call (M281 pattern): Ok on a clean Blood result;
/// DllFail / BloodErr / Truncated / Exc / Unsupported mean "fall back to stock". Unsupported (rc = 2) is the
/// typed fallback for a decision the Blood cannot make exactly -- it falls back to stock and, unlike Ok, is NOT
/// counted as success by call_count.
enum class Mf6Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported };
Mf6Status last_status();
uint64_t call_count();

/// The split fixed bytes (model_split_plan.cpp:105): {kSplitPromptFloor + ws_bytes + card0_side,
/// kSplitPromptFloor + ws_bytes + head_side}.
struct SplitFixed { uint64_t fixed0 = 0, fixed1 = 0; };
/// The dspark drafter split bytes (model_split_plan.cpp:92-94): dsp_head = dsp + kDrafterScratch;
/// dsp_card0 = dsp_head + output_weight_bytes.
struct DsparkSplit { uint64_t dsp_head = 0, dsp_card0 = 0; };

/// layer_cache_bytes (model_split_plan.cpp:51-61): kWindowSlots * win_row_bytes + (ratio != 0 && owns_cache)
/// rows * (latent_row_bytes + index_row_bytes) + 2 * ratio * kLatent * 4 + compress_workspace_bytes.
uint64_t blood_layer_cache_bytes(uint64_t k_window_slots, uint64_t win_row_bytes, uint64_t ratio, bool owns_cache,
                                 uint64_t rows, uint64_t latent_row_bytes, uint64_t index_row_bytes, uint64_t k_latent,
                                 uint64_t compress_workspace_bytes);
/// split_layer_bytes (model_split_plan.cpp:72-76): tensor_layer_bytes + layer_cache_bytes.
uint64_t blood_split_layer_bytes(uint64_t tensor_layer_bytes, uint64_t layer_cache_bytes);
/// index_source (layer_ops.hpp:36-41): the latest index source at or below il from {2,8,14,20,24,28,32,36}, -1 before.
int blood_index_source(int64_t il);
/// split_fixed (model_split_plan.cpp:105): {kSplitPromptFloor + ws_bytes + card0_side, ... + head_side}.
SplitFixed blood_split_fixed(uint64_t k_split_prompt_floor, uint64_t ws_bytes, uint64_t card0_side, uint64_t head_side);
/// per_moe_weight (model_split_plan.cpp:126): (room_total - base_total) * 3 / 4 / n_moe (if room_total > base_total
/// && n_moe > 0, else 0).
uint64_t blood_per_moe_weight(uint64_t room_total, uint64_t base_total, uint64_t n_moe);
/// dspark_split_bytes (model_split_plan.cpp:92-94): dsp_head = dsp + kDrafterScratch; dsp_card0 = dsp_head +
/// output_weight_bytes.
DsparkSplit blood_dspark_split_bytes(uint64_t dsp, uint64_t k_drafter_scratch, uint64_t output_weight_bytes);

}  // namespace basalt::core::mf6
