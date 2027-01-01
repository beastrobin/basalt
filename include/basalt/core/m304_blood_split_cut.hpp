// include/basalt/core/m304_blood_split_cut.hpp - the M304 gpu-mode split placement Blood bridge. The
// pure Blood m304_split_cut export (blood_m193.dll) cuts the model's layers over the cards of a
// gpu-mode split (src/model/multi_gpu.cpp split_cut + nearest_fit): the per-layer bytes' cumulative sum,
// the --diag-gpu-cut override, the main-first greedy cut, the share-based cut (card i ends where cards
// 0..i come nearest their shares of every card's bytes), the nearest-fit repair (the DP over cards x
// layers) and the per-card need and refusals. The stock split_cut consumes it under
// BLOOD_M304_SPLIT_CUT=1. C keeps the model's split_spec, the split_place device placement, the
// shares_for reading (gpu-share / bandwidth / free VRAM), the error text (card labels, shares, gib) and
// the device memory. This is the split lifecycle, distinct from the M298 expert tier and M301 peer deal.
//
// Opt-in: BLOOD_M304_SPLIT_CUT=1. Default off keeps the stock C++ split cut. A missing DLL or a Blood
// error leaves ok = false so the consumer keeps the stock cut (precise fallback). Success-only count.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::m304 {

struct SplitCutM {
    bool ok = false;
    int error = 0;              // 0 none, 1 layers over cards, 2 --diag-gpu-cut invalid,
                                // 3 a card would hold nothing, 4 a part does not fit.
    size_t error_card = 0;
    std::vector<int> first;     // per card: its first layer.
    std::vector<uint64_t> need; // per card: fixed plus its layers.
};

bool blood_split_cut_enabled();
uint64_t call_count();
// Raw test seam, does not count a call as consumed.
bool m304_run_raw(std::vector<uint8_t>& in,std::vector<uint8_t>& out);

SplitCutM blood_split_cut(size_t n, int L, const std::vector<uint64_t>& layer,
                          const std::vector<uint64_t>& fixed, const std::vector<uint64_t>& room,
                          int64_t diag_cut, bool main_first, bool sh_gpu_share,
                          const std::vector<double>& sh_of);

}  // namespace basalt::core::m304