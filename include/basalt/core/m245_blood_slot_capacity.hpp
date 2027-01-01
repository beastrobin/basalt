#pragma once
// M245: the expert tiers' slot / home capacity sizing in pure Blood (blood_m193.dll m245_slot_capacity),
// consumed by the stock core::policy under BLOOD_M245_SLOT_CAPACITY=1. Blood is the decision-maker for
// the host sizing / scaling / capacity decisions the stock ExpertTier open / plan / lend / peer / split
// and the memory_plan consume. C keeps the irreplaceable device memory, the file reads, the CUDA handles
// and the ExpertTier state.
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::m245 {

/// True when BLOOD_M245_SLOT_CAPACITY=1. Default off keeps the stock C++ policy.
bool blood_slot_capacity_enabled();

/// split_ram_share: the host RAM room a tier of n_layers of total_layers MoE layers counts toward
/// plan_homes's ram_cap.
uint64_t blood_split_ram_share(uint64_t whole_room, int n_layers, int total_layers);
/// peer_stripe_share: the target fraction of top GPU-resident ranks a peer card gets by memory
/// bandwidth for uniform-blob layers.
double blood_peer_stripe_share(double main_gbps, double peer_gbps, bool uniform);
/// slots_beside: slots per layer fitting free_bytes with keep left free, at most most.
int64_t blood_slots_beside(uint64_t free_bytes, uint64_t keep, uint64_t one_each, int64_t most);
/// homes_beside: homes per layer fitting free_bytes with keep left and per_off more for each of the most
/// experts a layer leaves off the card.
int64_t blood_homes_beside(uint64_t free_bytes, uint64_t keep, uint64_t one_each, uint64_t per_off, int64_t most);
/// grow_slots: extra slots per layer beside per_layer open ones, within the expert count and cap.
int64_t blood_grow_slots(uint64_t free_bytes, uint64_t room, uint64_t floor, uint64_t one_each, int64_t per_layer,
                         int n_expert, int64_t cap);
/// kv_floor_credit: the bytes of a KV floor held before the tier opens that an arrangement counts free.
uint64_t blood_kv_floor_credit(uint64_t floor_bytes, uint64_t one_conv, uint64_t caches, uint64_t beside,
                               uint64_t modules);
/// reclaim_slots: slots per layer a lent arena opens again with.
int64_t blood_reclaim_slots(uint64_t free_bytes, uint64_t room, uint64_t floor, uint64_t one_each, int64_t lent);
/// split_counts: what each card holds of every layer when the block deal gave it homes slots.
std::vector<int> blood_split_counts(int homes, const std::vector<uint64_t>& block_unit, uint64_t all_unit);
/// slot_state_room: the bytes of slot state a start keeps free beside the tier.
uint64_t blood_slot_state_room(uint64_t slot, int slots, bool frozen);

/// How many times the Blood slot capacity policy ran.
uint64_t call_count();

}  // namespace basalt::core::m245