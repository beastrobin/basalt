#pragma once
// M237: the expert tiers' dual-card bus split and peer placement in pure Blood (blood_m193.dll
// m237_bus_peer), consumed by the stock core::policy under BLOOD_M237_BUS_PEER=1. Blood is the
// decision-maker for how a decode window's misses split between the CPU, the main card's PCIe link and
// the peer card's link (bus_count, adaptive_bus_count, cold_bus_split, update_bus_share, bus_regime,
// adaptive_peer_bus_count) and where the peer cards hold the layers' second-card homes (split_homes,
// layer_slots, split_layers). C keeps the irreplaceable device memory, the PCIe copies, the CUDA
// streams and the ExpertTier / DecodeWindowBusController state.
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::m237 {

/// True when BLOOD_M237_BUS_PEER=1. Default off keeps the stock C++ policy.
bool blood_bus_peer_enabled();

struct BusSplit { int copies = 0; bool observe = false; };
struct PeerSplit { std::vector<int> per; std::vector<uint8_t> card; std::vector<int> at; };
struct PeerBlocks { std::vector<int> lo, hi; };

/// bus_count: how many of the `pinned` misses the bus fetches (misses go half to the CPU rounded up,
/// the rest to the bus; the `file` file-backed ones can only go to the CPU).
int blood_bus_count(int pinned, int file);
/// adaptive_bus_count: like bus_count, at `share` instead of the even split.
int blood_adaptive_bus_count(int pinned, int file, float share);
/// cold_bus_split: split the remaining cold reads between the bus and the CPU (rounding to the nearest
/// copy on a probe).
BusSplit blood_cold_bus_split(int copyable, int cpu_only, float share, bool probe);
/// update_bus_share: the share shrinks when the bus was busy, grows when idle, staying in [0.15, 0.95].
float blood_update_bus_share(float share, bool bus_busy, uint32_t obs);
/// bus_regime: 0 the short windows (at most kBusSmallMaxTokens tokens), 1 the longer ones.
int blood_bus_regime(int n_tokens);
/// adaptive_peer_bus_count: split the bus's misses between the two cards' links by their rates.
int blood_adaptive_peer_bus_count(int bus, double link0, double link1);
/// split_homes: the hottest peer ranks go round the cards by smooth weighted round robin.
PeerSplit blood_split_homes(const std::vector<int>& per, const std::vector<double>& weight);
/// layer_slots: slots per layer in proportion to `weights`, within [lo, hi].
std::vector<int64_t> blood_layer_slots(int64_t per_layer, const std::vector<float>& weights, int64_t lo, int64_t hi);
/// split_layers: contiguous blocks, the larger ones first.
PeerBlocks blood_split_layers(int n_layers, int n_cards);

/// How many times the Blood bus / peer policy ran.
uint64_t call_count();

}  // namespace basalt::core::m237