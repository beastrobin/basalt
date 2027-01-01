#pragma once
// M272: the Qwen4exp prefill chunk-level host scheduling / state transition in pure Blood
// (blood_m193.dll m272_prefill_ahead_handoff), consumed by the stock prefill/ahead.cpp copy_ahead +
// prefill/handoff.cpp finish under BLOOD_M272_PREFILL_AHEAD_HANDOFF=1. Blood plans the decision from the
// explicit current state; C executes the actual side effects (the CUDA event / stream / memcpy / async
// run_impl / stage DMA) and commits only the legal result.
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::m272 {

/// True when BLOOD_M272_PREFILL_AHEAD_HANDOFF=1. Default off keeps the stock C++ scheduling.
bool blood_prefill_ahead_handoff_enabled();

/// mode 0: ahead.cpp copy_ahead's plan (which experts to copy ahead, sorted most-rows-first, the parity,
/// the slot assignment, the skip guards).
struct CopyAheadPlanM {
    uint64_t skip = 0, b = 0, want_count = 0, n_cand = 0, slot_base = 0;
    uint64_t want_expert[512] = {0}, want_rows[512] = {0};
};
CopyAheadPlanM blood_copy_ahead_plan(int64_t ahead_n, int64_t L, int64_t c_le, int64_t guess_layer,
                                     bool skip_tail, bool qsa_kv_stream, uint64_t n_expert, uint64_t maxt,
                                     uint64_t stage, const int64_t* guess_rows, const int64_t* host_res,
                                     const uint64_t* peer_has, const uint64_t* ring_peer_excl_has,
                                     const uint64_t* src_pinned);

/// mode 1: handoff.cpp finish()'s state transition (kept / hand-off / callback, bf16, the hand-off buffer
/// check, the df_tap_slot rotation, the hand_buf toggle, the async launch).
struct FinishStateM {
    uint64_t state = 0, bf16 = 0, need_rows = 0, r_widen = 0, handoff_buf_ok = 0, df_tap_slot_new = 0,
               hand_buf_new = 0, async_launch = 0;
};
FinishStateM blood_finish_state(bool ple_land_ok, bool issuer_joinable, bool wait_issued_ok, uint64_t T,
                                uint64_t D, uint64_t n, uint64_t c0, uint64_t p0, bool next_, bool keep_last_,
                                bool on_chunk, bool on_chunk_needs_rows, bool keep_here, bool keep_here_p0T,
                                uint64_t hand_rows, bool hand_buf_null, uint64_t hand_row_bytes,
                                uint64_t hand_buf_, bool df_taps_empty, uint64_t df_taps_ring_size,
                                uint64_t df_tap_slot_, bool need_rows_in);

/// How many times the Blood prefill ahead/handoff policy ran.
uint64_t call_count();

}  // namespace basalt::core::m272