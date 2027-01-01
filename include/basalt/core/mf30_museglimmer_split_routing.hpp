#pragma once
// MF30: the MuseGlimmer split host routing and split decision in pure Blood (blood_m193.dll
// mf30_museglimmer_split_routing), consumed by the stock museglimmer split.cpp CardCut::card_of + split.hpp CardCut dims
// / split_stage / split_auto_cut + split.cpp split_spec_of fixed/room + split_run.hpp launch_split under
// BLOOD_MF30_MUSEGLIMMER_SPLIT_ROUTING=1. Blood is the decision-maker for the MuseGlimmer split host routing and split
// decision -- the layer->card routing (card_of: c = 0; while c + 1 < cards() && l >= first[c + 1] ++c; return c), the
// card cut split decision (split = cards() > 1), the split stage (split_stage: cards() != 2 || has_stq || kv !=
// KvType::I8 -> None; !mx8 && device_of(0) != device_of(1) -> Slabs; else the else stage), the split auto cut
// (split_auto_cut: mode == Split && cards.size() > 1 && given.empty() && diag_cut <= 0), the split spec fixed/room
// (split_spec_of: fixed = card_fixed + (i == 0 ? main_fixed : 0); keep = i == 0 ? reserve : kSplitMargin; room = free >
// keep ? free - keep : 0) and the launch split route (launch_split: for c step cards: launch(c) + wait(c, (c + 1) %
// cards); then launch(cards) the optional head back on the main card); C keeps the actual CUDA kernels / BLAS / device
// IO (the cudaMalloc / cudaMemcpy / cudaEventRecord / cudaStreamWaitEvent / cudaGraphLaunch / the window_gemm / the
// batch_window / the peer copy / the split_blas BLAS / the split_forward / the split_heads / the cuBLAS handle / the VMM
// granule / the rope tables / the graph capture). This is the MuseGlimmer split host routing and split decision (the
// museglimmer split, EXCLUDING CUDA kernels / BLAS / device IO and CP video); focus the host routing and split decision.
// Don't duplicate MF4 (MuseGlimmer shared session lifecycle) / MF14 (MuseGlimmer own session state / continuation /
// cache lifecycle) / MF22 (MuseGlimmer true text continuation / prefill / decode host control). The MuseGlimmer pack
// (Muse-Glimmer-1.5-30B-NVFP4, local) is read-only metadata (not loaded). No real model load, GPU0/1/8085/8185/BF16/
// Source provenance comment omitted.
// OFF keeps the full stock formula; a missing DLL or a Blood error falls back to stock (safe).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf30 {

/// True when BLOOD_MF30_MUSEGLIMMER_SPLIT_ROUTING=1. Default off keeps the stock MuseGlimmer split host routing and
/// split decision.
bool blood_mf30_enabled();

/// The typed run status of the last mf30_museglimmer_split_routing call (M281 pattern): Ok on a clean Blood result;
/// DllFail / BloodErr / Truncated / Exc / Unsupported mean "fall back to stock". Unsupported (rc = 2) is the typed
/// fallback for a decision the Blood cannot make exactly -- it falls back to stock and, unlike Ok, is NOT counted as
/// success by call_count.
enum class Mf30Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported };
Mf30Status last_status();
uint64_t call_count();

/// CardCut::card_of (split.cpp:27-31): c = 0; while c + 1 < cards() && l >= first[c + 1] ++c; return c (the layer->card
/// routing: the card whose [begin, end) contains l). first0..first3 are the CardCut::first array entries (up to 4 cards;
/// n_cards <= 4).
uint64_t blood_card_of(int64_t l, int64_t n_cards, int64_t first0, int64_t first1, int64_t first2, int64_t first3);

/// CardCut::split (split.hpp:30): split = cards() > 1 (the card cut is a split when it takes more than one card).
uint64_t blood_card_cut_split(int64_t n_cards);

/// split_stage (split.hpp:41-43): cards() != 2 || has_stq || kv != KvType::I8 -> None (0); !mx8 && device_of(0) !=
/// device_of(1) -> Slabs (1); else the else stage (2).
uint64_t blood_split_stage(int64_t cards_count, bool has_stq, bool kv_is_i8, bool mx8, bool dev0_ne_dev1);

/// split_auto_cut (split.hpp:68-69): mode == Split && cards.size() > 1 && given.empty() && diag_cut <= 0 -> true (the cut
/// was picked automatically and may retry a nearby cut on a post-load floor miss).
uint64_t blood_split_auto_cut(bool mode_is_split, bool cards_count_gt1, bool given_empty, bool diag_cut_le0);

/// split_spec_of fixed/room (split.cpp:44-48): fixed = card_fixed + (i == 0 ? main_fixed : 0); keep = i == 0 ? reserve :
/// kSplitMargin; room = free > keep ? free - keep : 0.
struct SplitSpecFixedRoomCheck { uint64_t fixed; uint64_t room; };
SplitSpecFixedRoomCheck blood_split_spec_fixed_room(uint64_t i, uint64_t card_fixed, uint64_t main_fixed,
                                                    uint64_t reserve, uint64_t free, uint64_t k_split_margin);

/// launch_split route (split_run.hpp:41-44): for c step cards: launch(c) + wait(c, (c + 1) % cards); then launch(cards)
/// the optional head back on the main card (the split run host routing). loop_launches = cards, total_launches = cards +
/// 1 (incl head), wait_ring_size = cards.
struct LaunchSplitRouteCheck { uint64_t loop_launches; uint64_t total_launches; uint64_t wait_ring_size; };
LaunchSplitRouteCheck blood_launch_split_route(uint64_t cards);

}  // namespace basalt::core::mf30
