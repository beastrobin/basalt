// include/basalt/core/m301_blood_peer_deal.hpp - the M301 gpu-mode peer deal Blood bridge. The pure
// Blood m301_peer_deal export (blood_m193.dll) plans the deal of what a model divides among its peers
// (src/model/peer_hooks.cpp deal_peers): the block deal (each peer a contiguous block of layers, by
// split_by_bytes) or the expert deal (one by one, hottest first, by deal_experts), the gpu-share cap on
// the peers' rooms, the measured-link shares, the refusal of a peer that would hold nothing, and the
// prompt stages. The stock deal_peers consumes it under BLOOD_M301_PEER_DEAL=1. C keeps the peer_shares /
// shares_for reading (the GpuCards gpu-share / free-VRAM / bandwidth config), the peer_holds_nothing
// refusal text and the device memory; the split_by_bytes DP (M241), split_layers (M237), deal_experts and
// stage_cuts are inlined into Blood so the deal is self-contained.
//
// Opt-in: BLOOD_M301_PEER_DEAL=1. Default off keeps the stock C++ deal. A missing DLL or a Blood error
// leaves ok = false so the consumer keeps the stock deal (precise fallback). Success-only count.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "basalt/model/peer_hooks.hpp"

namespace basalt::core::m301 {

struct PeerDealM {
    bool ok = false;
    bool error = false;          // a peer would hold nothing.
    size_t refuse_card = 0;      // the peer that would hold nothing.
    bool main_holds_all = false; // the refusal's reason: the main card holds every expert (vs no room).
    int homes = 0;
    std::vector<int> first, end;
    std::vector<int> owner;
    std::vector<int64_t> held;
    std::vector<uint64_t> bytes;
    std::vector<int> stage_first;
};

bool blood_peer_deal_enabled();
uint64_t call_count();
// Raw test seam; never counts a call as consumed.
bool m301_run_raw(std::vector<uint8_t>& in, std::vector<uint8_t>& out);

// `room` is the full per-card free-less-keep room (n entries, the main card's unused); `reserves` is the
// peers' reserves (reserve_for(i) for i in 0..peers); `shares` is peer_shares(c, Experts) (n f64 bits);
// `stage_shares` is shares_for(c, Stages).of (n f64 bits); `link_gbps` is the spec's measured links (n).
PeerDealM blood_deal_peers(size_t n, int deal, const std::vector<uint64_t>& unit, uint64_t block_most,
                           bool main_holds_all, bool given, int stage_layers, int stage_lo, int n_layers,
                           const std::vector<uint64_t>& room, const std::vector<uint64_t>& reserves,
                           const std::vector<double>& shares, const std::vector<double>& stage_shares,
                           const std::vector<double>& link_gbps);

}  // namespace basalt::core::m301