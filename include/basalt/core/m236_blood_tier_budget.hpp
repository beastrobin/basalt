#pragma once
// M236: the expert tiers' placement and RAM budget in pure Blood (blood_m193.dll m236_tier_budget),
// consumed by the stock core::policy tier placement / budget under BLOOD_M236_TIER_BUDGET=1. Blood is
// the decision-maker for where the experts live (plan_homes: how many of a layer's experts the main
// card homes, the second card homes, RAM pins and the file holds) and how the host RAM is budgeted
// across the tiers (split_ram_budgets, scale_share, v8_cap_places, unified_file_cache_slots,
// unified_carve_homes). C keeps the irreplaceable device memory, the file reads, the CUDA handles and
// the ExpertTier state.
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core::m236 {

/// True when BLOOD_M236_TIER_BUDGET=1. Default off keeps the stock C++ policy.
bool blood_tier_budget_enabled();

struct Homes { int main = 0, peer = 0, ram = 0, file = 0; };
struct SplitRamStage { uint64_t demand_bytes = 0, one_each_ram = 0; };

/// plan_homes: where a layer's experts live (the main card's homes, the second card's homes, the RAM
/// pins and the file), from the expert count, the main / peer / RAM slots and the RAM cap (-1 = the
/// tier's size was given).
Homes blood_plan_homes(int n_expert, int main_slots, int peer_slots, int ram_slots, int ram_cap);
/// scale_share: the overflow-safe floor(total * part / whole), capped at total.
uint64_t blood_scale_share(uint64_t total, uint64_t part, uint64_t whole);
/// split_ram_budgets: the host RAM budget across the split stages in proportion to each stage's demand,
/// preserving a 1-slot cache floor (2 * one_each_ram) for every active stage whenever the floors fit.
std::vector<uint64_t> blood_split_ram_budgets(const std::vector<SplitRamStage>& stages, uint64_t total_ram_bytes);
/// v8_cap_places: the cap_places for a v8 per-expert tier.
uint64_t blood_v8_cap_places(int n_expert, int main_homes, int peer_slots, uint64_t slice_room,
                             uint64_t compact_ram_total, uint64_t one_each_ram, uint64_t main_homes_bytes);
/// unified_file_cache_slots: the target pinned RAM slots per layer to carve on a unified-memory GPU.
int blood_unified_file_cache_slots(int n_expert, int main_homes, int peer_slots, int top_k);
/// unified_carve_homes: the main-card home slots to yield on a unified-memory GPU so want_ram pinned
/// RAM slots fit above tier_reserve.
int blood_unified_carve_homes(uint64_t host_avail, int main_homes, uint64_t one_each_gpu, uint64_t one_each_ram,
                              uint64_t gpu_reserve, uint64_t tier_reserve, int want_ram, int min_main);

/// How many times the Blood tier budget ran.
uint64_t call_count();

}  // namespace basalt::core::m236