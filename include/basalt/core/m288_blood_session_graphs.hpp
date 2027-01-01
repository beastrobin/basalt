#pragma once
// M288 (part 2): the Qwen4 decode session_graphs host scheduling in pure Blood (blood_m193.dll
// m288_session_graphs), consumed by the stock decode/session_graphs.cpp under BLOOD_M288_SESSION_GRAPHS=1.
// Blood plans the host scheduling decisions from the explicit current state; C keeps the CUDA graph
// capture / instantiation / launch / events / streams / device buffers.
#include <cstdint>

namespace basalt::core::m288 {

/// True when BLOOD_M288_SESSION_GRAPHS=1. Default off keeps the stock C++ scheduling.
bool blood_session_graphs_enabled();

/// mode 0: the capture plan - the layer range normalisation, the per-layer QSA-state selection (the QSA
/// layer's running index vs the primary), the qsa_index trajectory, gr.n, the pre / post split + the
/// split capture's allocation (preA / preB / preP[5]).
struct CapturePlanM {
    bool ok = false;
    uint64_t lo = 0, hi = 0, n = 0, split = 0, qsa_index_final = 0, alloc_preA = 0, alloc_preP = 0;
    uint64_t qst_sel[128] = {0};
};
CapturePlanM blood_capture_plan(uint64_t n_layers, int64_t layer_lo, int64_t layer_hi, bool split,
                                uint64_t qsa_ord0, uint64_t qsa_primary, const uint64_t* qsa);

/// mode 1: the replay plan - the replay guard validation + the per-layer graph selection (execs / posts /
/// preA / preB / preP[k-1]) + the prefix graph selection (k == 5 -> execs, else preP[k-1]) + the k range
/// + the events per layer. variant: 0 replay, 1 replay_full, 2 stages, 3 stage_sweep, 4 stage_prefixes.
struct ReplayPlanM {
    bool ok = false;   // the bridge ran Blood successfully.
    uint64_t plan_ok = 0;   // Blood's guard-based ok (guard_fail == 0 && k_valid != 0).
    uint64_t guard_fail = 0, events_per_layer = 0, k_valid = 0, prefix_uses_execs = 0;
    uint64_t graph_sel[128] = {0};
};
ReplayPlanM blood_replay_plan(uint64_t variant, bool captured, uint64_t n, uint64_t n_layers, bool posts_null,
                              bool split_captured, bool preA_null, bool preB_null, bool preP0_null,
                              uint64_t k);

/// mode 2: the free plan - which graph arrays to free (execs / posts / preA / preB / preP[5]) + the reset.
struct FreePlanM {
    bool ok = false;
    uint64_t free_execs = 0, free_posts = 0, free_preA = 0, free_preB = 0, preP_free = 0, reset_n = 0,
            reset_captured = 0;
};
FreePlanM blood_free_plan(bool has_execs, bool has_posts, bool has_preA, bool has_preB, uint64_t preP_null_mask);

/// How many times the Blood session_graphs scheduling ran successfully (success-only count).
uint64_t call_count();

}  // namespace basalt::core::m288