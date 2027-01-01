#pragma once
// M241: the expert tiers' peer block sizing in pure Blood (blood_m193.dll m241_peer_block), consumed by
// the stock core::policy under BLOOD_M241_PEER_BLOCK=1. Blood is the decision-maker for how the layers
// are split into contiguous blocks across the peer cards and how many peer slots each card holds
// (split_by_bytes, compact_peer_slots, uniform_peer_slots). C keeps the irreplaceable device memory,
// the file reads, the CUDA handles and the ExpertTier peer state.
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::m241 {

/// True when BLOOD_M241_PEER_BLOCK=1. Default off keeps the stock C++ policy.
bool blood_peer_block_enabled();

struct PeerBlocks { std::vector<int> lo, hi; };

/// split_by_bytes: the contiguous split (in card order, every card holding at least one layer) that gives
/// every layer the most second-card homes `homes` such that each card's block fits its room; `reserves`
/// per card (missing entries use zero). `homes` 0 when even one home per layer does not fit or there are
/// more cards than layers.
PeerBlocks blood_split_by_bytes(const std::vector<uint64_t>& layer_bytes, const std::vector<uint64_t>& room,
                                const std::vector<uint64_t>& reserves, int n_expert, int& homes);
/// compact_peer_slots: the exact uniform peer homes per layer when each peer slot is sized to its
/// assigned expert's 256-byte-aligned blob (`ranked_bytes[l * n_expert + rank_offset[l] + s]`).
int blood_compact_peer_slots(const std::vector<int>& lo, const std::vector<int>& hi,
                             const std::vector<uint64_t>& ranked_bytes, int n_layers, int n_expert,
                             const std::vector<int>& rank_offset, const std::vector<uint64_t>& room,
                             const std::vector<uint64_t>& reserve, uint64_t read_past);
/// uniform_peer_slots: the second-card homes every layer gets (the fewest any card holds for its own block).
int blood_uniform_peer_slots(const std::vector<uint64_t>& room, const std::vector<uint64_t>& block_bytes,
                             uint64_t reserve, int n_expert);

/// How many times the Blood peer block policy ran.
uint64_t call_count();

}  // namespace basalt::core::m241