#pragma once
// M247: the remaining non-CUDA tier_policy decisions in pure Blood (blood_m193.dll m247_tier_rest),
// consumed by the stock core::policy under BLOOD_M247_TIER_REST=1. Blood is the decision-maker for the
// host decisions the stock ExpertTier open / peer / places / ram / share / split and the
// peer_experts_run / memory_plan consume. C keeps the irreplaceable device memory, the file reads, the
// CUDA handles and the ExpertTier state (the templates keep their C++ callback / storage boundary).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::m247 {

/// True when BLOOD_M247_TIER_REST=1. Default off keeps the stock C++ policy.
bool blood_tier_rest_enabled();

/// unified_carve_homes_by_bytes: the main-card homes to yield so want_ram pinned RAM slots fit above
/// tier_reserve. homes_bytes[h - min_main] is the VRAM bytes of h homes (C builds it from the callback).
uint64_t blood_unified_carve_homes_by_bytes(uint64_t host_avail, int main_homes, uint64_t one_each_ram,
                                            uint64_t gpu_reserve, uint64_t tier_reserve, int want_ram, int min_main,
                                            const std::vector<uint64_t>& homes_bytes);
/// place_of_rank: where the expert at routing rank r lives (0 Main, 1 Peer, 2 Ram, 3 File).
int blood_place_of_rank(int h_main, int h_peer, int h_ram, int copies, int r, double peer_share);
/// swap_sizes_of_ranks: the distinct expert sizes among a start's GPU homes that also appear in its RAM
/// tier (ordered by first appearance in RAM).
std::vector<uint64_t> blood_swap_sizes_of_ranks(int h_main, int h_peer, int h_ram, int copies, int n_expert,
                                                bool include_peer, const std::vector<uint64_t>& size);
/// split_trim: the PeerSplit of only the first homes peer ranks. Returns per (n_cards), card and at
/// (min(homes, n_cards)); card is uint8 (matching PeerSplit.card).
void blood_split_trim(int n_cards, int homes, const std::vector<uint8_t>& card, const std::vector<int>& at,
                      std::vector<int>& per_out, std::vector<uint8_t>& card_out, std::vector<int>& at_out);
/// lead_dup_in_layer: how many of a layer's copy slots take an expert the second card homes.
int64_t blood_lead_dup_in_layer(int64_t base_n, int64_t homes_ram, int64_t homes_peer, int64_t places);
/// lead_places_fit: the most RAM places whose duplicates fit in room_bytes (binary search).
/// bytes_for[places - homes_ram] is the bytes of every layer's duplicates at that many places.
int blood_lead_places_fit(int homes_ram, int cap, uint64_t room_bytes, const std::vector<uint64_t>& bytes_for);
/// peer_groups: the second card's grouped-kernel group count.
int64_t blood_peer_groups(int64_t n_tok, double peer_share);
/// peer_share_tune_budget: the peer VRAM budget for prompt-share tuning.
uint64_t blood_peer_share_tune_budget(uint64_t free_bytes, uint64_t base_peer, uint64_t peer_reserve,
                                      uint64_t acc_keep, uint64_t prefill_keep);
/// resident_budget_limited_by_ram: whether the resident budget is limited by RAM.
bool blood_resident_budget_limited_by_ram(uint64_t resident_budget, uint64_t avail_room, int file_experts,
                                          bool diag_ram_given);
/// PeerMoveGate::allow: the starvation-free peer-move queue gate. Returns allow and the new gate /
/// cap_layer.
bool blood_peer_move_gate_allow(int gate, int cap_layer, int layer, int n_layers, uint64_t in_flight, uint64_t cap,
                                bool layer_busy, int& new_gate, int& new_cap_layer);

// M249: the trivial tier_policy helpers, merged into the m247 export (no separate bridge).
/// owner_of: which card owns a layer (-1 when none).
int blood_owner_of(int n, const std::vector<int>& lo, const std::vector<int>& hi, int layer);
/// local_slot: (layer - lo[owner]) * homes_peer + n.
int blood_local_slot(int n, const std::vector<int>& lo, const std::vector<int>& hi, int homes_peer, int layer,
                     int n_slot);
/// seed_stamp: the recency stamp of the put-th expert.
uint64_t blood_seed_stamp(uint64_t top, int64_t put);
/// copy_first: the lend / take-back order.
bool blood_copy_first(bool a_ram_homed, uint64_t a_stamp, bool b_ram_homed, uint64_t b_stamp);
/// holds_exact: the exact-count check.
bool blood_holds_exact(int64_t asked, int64_t base, int64_t ext);
/// pieces: copies of at most kPieceBytes (1 MiB) needed for bytes.
int blood_pieces(uint64_t bytes);
/// staging_possible: the staging lower bound.
bool blood_staging_possible(uint64_t free_bytes, uint64_t one_each, uint64_t per_off, int64_t experts);

/// How many times the Blood tier-rest policy ran.
uint64_t call_count();

}  // namespace basalt::core::m247