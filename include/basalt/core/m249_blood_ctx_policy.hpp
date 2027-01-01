#pragma once
// M249: the deepseek41 text-model prefill / decode context policy in pure Blood
// (blood_m193.dll m249_ctx_policy), consumed by the stock ctxp (context_policy.hpp, free of CUDA) under
// BLOOD_M249_CTX_POLICY=1. Blood is the decision-maker for how long a context the compressed caches can
// hold, the two-card drafter placement and the cache / workspace sizing; C keeps the irreplaceable
// device memory, the CUDA streams and the model state (the refusal / warning strings stay stock).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::m249 {

/// True when BLOOD_M249_CTX_POLICY=1. Default off keeps the stock ctxp policy.
bool blood_ctx_policy_enabled();

/// plan_context: the context from --max-context, the model's native maximum and the free device memory.
/// refuse_code: 0 ok, 1 below kMinContext, 2 past native, 3 need over half the free memory. warn_code:
/// 0 none, 1 a quarter or more. Returns the context (0 when refused), the codes and the need bytes.
uint64_t blood_plan_context(int64_t requested, int64_t native, uint64_t free_bytes,
                            const std::vector<int>& ratios, int fmt, int64_t& context_out, int& refuse_code,
                            int& warn_code, uint64_t& need_out);
/// choose_drafter_card: the card the drafter of a two-card split runs on (0 / 1).
int blood_choose_drafter_card(uint64_t room0, uint64_t room1, uint64_t base0, uint64_t base1, uint64_t exp0,
                              uint64_t exp1, uint64_t drafter_head, uint64_t drafter_card0, bool same_device);
/// cache_bytes / context_bytes / workspace_bytes / cache_rows.
uint64_t blood_cache_bytes(int64_t positions, const std::vector<int>& ratios, int fmt);
uint64_t blood_workspace_bytes(int64_t positions);
uint64_t blood_context_bytes(int64_t positions, const std::vector<int>& ratios, int fmt);
uint64_t blood_cache_rows(int64_t positions, int64_t ratio);
/// owns_cache: the kv-source layers. split_cuts: the valid layer-split cuts.
bool blood_owns_cache(int layer, int ratio);
std::vector<int> blood_split_cuts(int n_layers);
/// pool_refusal: whether the KV pool cannot back the first position.
bool blood_pool_refusal(uint64_t budget, uint64_t first);
/// mean_expert_slot_bytes: each split card's mean routed-expert blob size.
void blood_mean_expert_slot_bytes(const std::vector<uint64_t>& layer_avg_blob, int cut, uint64_t out[2]);

/// How many times the Blood context policy ran.
uint64_t call_count();

}  // namespace basalt::core::m249