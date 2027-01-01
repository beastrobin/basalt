#pragma once
// M243: the expert tiers' peer promotion in pure Blood (blood_m193.dll m243_peer_promo), consumed by
// the stock core::policy under BLOOD_M243_PEER_PROMO=1. Blood is the decision-maker for whether a
// promotion into the second card is preferred over the main card (prefer_peer_promotion: the LRU victim
// age + the memory-bandwidth ratio + the per-layer EMA load balance) and the per-layer active
// background rebalance direction (peer_rebalance_dir). C keeps the irreplaceable device memory, the
// PCIe copies, the CUDA streams and the ExpertTier peer state.
#include <cstdint>
#include <string>

namespace basalt::core::m243 {

/// True when BLOOD_M243_PEER_PROMO=1. Default off keeps the stock C++ policy.
bool blood_peer_promo_enabled();

/// prefer_peer_promotion: whether a promotion into the second card is preferred over the main card,
/// combining the LRU victim age with the memory-bandwidth ratio and the per-layer EMA load balance for
/// uniform-blob layers (falling back to the legacy age margin when the blob sizes vary or the
/// bandwidth is unknown).
bool blood_prefer_peer_promotion(uint64_t peer_stamp, uint64_t main_stamp, bool has_main, double main_gbps,
                                 double peer_gbps, float ema_main, float ema_peer, bool uniform_blobs);
/// peer_rebalance_dir: the per-layer active background rebalance direction (+1 moves one hot main-card
/// copy onto the peer in the background, 0 holds).
int blood_peer_rebalance_dir(double main_gbps, double peer_gbps, float ema_main, float ema_peer);

/// How many times the Blood peer promotion policy ran.
uint64_t call_count();

}  // namespace basalt::core::m243