#pragma once
// M233: the expert cache's host replacement / admission policy in pure Blood (blood_m193.dll
// m233_tier_policy), consumed by the stock core::policy tier rules under BLOOD_M233_TIER_POLICY=1.
// Blood is the decision-maker for the LRU / use-based victim picking (pick_victim,
// pick_fitting_victim_by_use), the promotion scoring (look_score, yields_before), the repeat-miss
// admission (repeat_miss, count_use, count_look), the RAM half-life (look_half_life, use_half_life)
// and the file-cache refill (refill_cache). C keeps the irreplaceable ExpertTier state (ram_idx_ /
// stamp_ / used_ / looks_ / tick_ / visited_ / visits_ / ram_in_flight), the device memory, the file
// reads and the CUDA handles.
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::m233 {

/// True when BLOOD_M233_TIER_POLICY=1. Default off keeps the stock C++ policy.
bool blood_tier_policy_enabled();

struct CountUse { bool admitted = false; uint64_t new_uses = 0; };
struct MarkPromptHits { uint64_t new_stamp = 0, picks = 0; };
enum RefillCache : uint64_t { kBypass = 0, kBypassOnLinux = 1, kUse = 2 };

/// pick_victim: the least recently used pinned expert (idx[e] >= 0) not in busy, ties to the lowest
/// id. -1 when none.
int blood_pick_victim(const std::vector<int32_t>& idx, const std::vector<uint64_t>& stamp,
                      const std::vector<int32_t>& busy);
/// pick_fitting_victim_by_use: the pinned expert whose place (caps_table[idx[e]]) holds need_bytes and
/// is evictable (evictable_mask[e]), with the fewest lookups (look_score), the longest ago among
/// equals (stamp), the tightest place among equals (cap). -1 when none.
int blood_pick_fitting_victim_by_use(const std::vector<int32_t>& idx, const std::vector<uint64_t>& stamp,
                                     const std::vector<uint64_t>& looks, uint64_t now, uint64_t recent_span,
                                     uint64_t need_bytes, const std::vector<uint64_t>& caps_table,
                                     const std::vector<uint64_t>& evictable_mask);
/// look_score: a recent hit (stamp within recent_span of now) is worth two extra lookups.
uint64_t blood_look_score(uint64_t looks, uint64_t stamp, uint64_t now, uint64_t recent_span);
/// yields_before: a gives way before b when it has fewer lookups, else the longer-ago stamp.
bool blood_yields_before(uint64_t looks_a, uint64_t stamp_a, uint64_t looks_b, uint64_t stamp_b);
/// repeat_miss: the previous miss (token + 1 of last) within the window.
bool blood_repeat_miss(uint64_t last, uint64_t token, int window);
/// count_use: one more CPU use; true (and the count restarts) when it reaches the threshold.
CountUse blood_count_use(uint64_t uses, int threshold);
/// count_look: one more lookup, capped at kLookCap (15).
uint64_t blood_count_look(uint64_t looks);
/// look_half_life: the RAM share's half-life (victim_half_life when set, else kUseHalfLife 128 when a
/// file cache and a RAM tier both hold experts and not frozen, else 0).
int blood_look_half_life(int victim_half_life, int file, int ram, bool frozen);
/// refill_cache: how the tier refills experts from the file (Use / Bypass / BypassOnLinux).
uint64_t blood_refill_cache(bool ram_given, bool several_cards, uint64_t spilled, uint64_t room);
/// file_lookup: which CPU lookup the SSD share counts.
bool blood_file_lookup(bool in_ram_place, bool reading);
/// recent_look_span: eight windows of extra weight for a burst of hits.
uint64_t blood_recent_look_span(int n_layers);
/// mark_prompt_hits: the latest chunk's stamp for as many verification rows as it read.
MarkPromptHits blood_mark_prompt_hits(const std::vector<int64_t>& rows, int top_k, uint64_t now);
/// use_half_life: whether the tokens cross a kUseHalfLife (128) boundary.
bool blood_use_half_life(uint64_t token, uint64_t n);
/// crosses: whether the tokens from `token` to `token + n` cross a multiple of `period`.
bool blood_crosses(uint64_t token, uint64_t n, uint64_t period);

/// How many times the Blood tier policy ran.
uint64_t call_count();

}  // namespace basalt::core::m233