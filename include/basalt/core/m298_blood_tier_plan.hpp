// include/basalt/core/m298_blood_tier_plan.hpp - the M298 expert tier placement orchestration Blood
// bridge. The pure Blood m298_tier_plan export (blood_m193.dll) sizes an expert tier from a TierAsk
// (the copies / homes / RAM / file split, the base and start slots per layer and their bytes) and does
// the per-card accounting on top (the experts resident at start and at the whole context, the bytes, the
// experts the host computes). The stock src/model/memory_plan.cpp plan_tier / plan_tier_card consume it
// under BLOOD_M298_TIER_PLAN=1. C keeps the platform-dependent RAM reading (ram_usable / ram_tier_room /
// file_cache_keep's usable / usable_phys / whole / plan_extra), the device memory, the file reads and the
// CUDA handles; the core::policy primitives (slots_beside / homes_beside / grow_slots / kv_floor_credit /
// plan_homes, M245 / M236) are inlined into Blood so the orchestration is self-contained.
//
// Opt-in: BLOOD_M298_TIER_PLAN=1. Default off keeps the stock C++ tier plan. A missing DLL or a Blood
// error leaves ok = false so the consumer keeps the stock plan (safe fallback). Success-only count.
#pragma once

#include <cstdint>
#include <vector>

#include "basalt/model/memory_plan.hpp"

namespace basalt::core::m298 {

// mode 0: the tier plan. `usable` / `usable_phys` / `whole` / `plan_extra` are the platform RAM reading
// C computes (ram_usable / ram_tier_room / plan_reserve); Blood inlines the rest.
struct TierPlanM {
    bool ok = false;
    int room = 0, main = 0, peer = 0, ram = 0, file = 0;
    int64_t base = 0, start = 0;
    uint64_t one_each = 0, one_each_ram = 0;
};

// mode 1: the per-card accounting on top of the tier plan. `fit_empty`: the tier could not open (f = {});
// `refuse_card`: p.why = refusal (p.why was empty and the main card cannot hold the tier).
struct TierCardM {
    bool ok = false;
    int64_t experts = 0;
    uint64_t expert_bytes = 0;
    int64_t experts_full = 0;
    int64_t host_experts_add = 0;
    uint64_t host_expert_bytes_add = 0;
    bool fit_empty = false;
    bool refuse_card = false;
};

bool blood_tier_plan_enabled();
uint64_t call_count();
// Raw test seam; never counts a call as consumed.
bool m298_run_raw(std::vector<uint8_t>& in, std::vector<uint8_t>& out);

TierPlanM blood_plan_tier(const model::TierAsk& a, uint64_t usable, uint64_t usable_phys, uint64_t whole,
                          uint64_t plan_extra);
TierCardM blood_plan_tier_card(const model::CardMemory& c, int n_expert, int n_layers, int top_k,
                               uint64_t caches, const model::TierFit& f, bool why_empty);

}  // namespace basalt::core::m298