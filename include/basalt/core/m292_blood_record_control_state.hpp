#pragma once
// M292: the Qwen4 verify record's control-state open/join state machine in pure Blood
// (blood_m193.dll m292_record_control_state), consumed by the stock decode/verify/record_layer.cpp
// pre() + record_moe.cpp post() under BLOOD_M292_RECORD_CONTROL_STATE=1. Blood plans the next control
// state from the CURRENT state + each layer's ACTUAL record conditions; C keeps the CUDA launches /
// events / streams / device buffers and applies the next state.
#include <cstdint>

namespace basalt::core::m292 {

/// True when BLOOD_M292_RECORD_CONTROL_STATE=1. Default off keeps the stock C++ state machine.
bool blood_record_control_state_enabled();

/// mode 0: the pre(l) control-state transitions - flush_comb, the pf join + open, the ple join / fork,
/// the comb form (the dec_hc read), the lz join, the mid chain's error guard + mid_ord increment,
/// ring_fork = pk_ring, sh_gate_late. The next state + the decisions.
struct PreTransitionM {
    bool ok = false;
    uint64_t comb_def = 0, pf_open = 0, ple_open = 0, lz_open = 0, ring_fork = 0, mid_ord = 0, mid_error = 0,
            flush_comb = 0, pf_join = 0, ple_join_or_fork = 0, lz_join = 0, sh_gate_late = 0, comb_form = 0;
};
PreTransitionM blood_pre_transition(uint64_t l, bool comb_def, bool pf_open, bool ple_open, bool lz_open,
                                    uint64_t ring_fork, uint64_t mid_ord, bool pending, bool dec_hc,
                                    bool l_is_1, bool ple_on, bool ple_side, bool lazy_layer, bool mid_ok,
                                    bool pk_ring, bool next_qsa_pf, bool sh_pair, bool dm, bool n_gt_1,
                                    bool tp_sync_null, bool comb_next_l);

/// mode 1: the post(l) control-state transitions - the ring join, the lz open (the lazy GDN fork), the
/// comb defer (comb_next).
struct PostTransitionM {
    bool ok = false;
    uint64_t ring_join = 0, lz_open = 0, comb_def = 0;
};
PostTransitionM blood_post_transition(bool ring_fork, bool comb_def, bool lz_open_cond, bool comb_next_l);

/// mode 2: comb_next(l) = T <= comb_columns(l+1) && l+1 < le && !steered(l) && dec_hc && K <= 16.
struct CombNextM { bool ok = false; uint64_t comb_next = 0; };
CombNextM blood_comb_next(uint64_t T, uint64_t comb_columns_next, uint64_t le, bool steered_l, bool dec_hc,
                          uint64_t K, uint64_t l);

/// How many times the Blood control-state machine ran successfully (success-only count).
uint64_t call_count();

}  // namespace basalt::core::m292