#pragma once
// Astra P0 (M325): the qwen4exp Engine::round_begin phased host scheduling Blood ABI bridge (blood_m193.dll
// astra_round_begin_host). Blood decides the round's host planning - the phase plan (the loan-return condition, the
// pipe upkeep drain count, the kept-buffer release, the slots_running_ / kv_keep_routed / give_back_due updates, the
// adaptive branch, the 256 / 2000 window stats triggers), the adaptive re-plan (after re-capturing ba_join /
// xq_advance - the round is planned in PHASES, never from one round-start snapshot), and the pipeline admission
// reason (the EXACT stock order 1 -> 2 -> 3 -> 7 -> 4/5/6 with the first failing verifier why_v and the row count
// why_r). C++ keeps the actual device / OS / CUDA operations (finish_loan_return, ba_join, the thread task
// submission, xq_advance, xq_round, adapt, res_upload, apply_pending, trims_due_apply, room_take, pipe_give_back,
// release_kept_own, the verifier queries, the timing, the logging). The stock batch.cpp Engine::round_begin consumes
// it under BLOOD_ASTRA_ROUND_BEGIN=1; a missing DLL or a Blood error falls back to stock (safe).
#include <cstdint>
#include <vector>

namespace basalt::core::astra_round {

/// The typed dispatch status. The consumer (batch.cpp Engine::round_begin) gates on Ok and falls back to the
/// EXACT stock decision on any infra failure - never a bare default that silently differs from stock.
enum class AstraP0Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported, ThreadFail, Trap };
AstraP0Status last_status();

/// True when BLOOD_ASTRA_ROUND_BEGIN=1. Default off keeps the stock inline round_begin scheduling.
bool blood_m325_enabled();

/// The success-only dispatch count (a DllFail / BloodErr / Truncated / Exc / Unsupported / ThreadFail / Trap
/// dispatch is not counted).
uint64_t call_count();

/// mode 0 - the round phase plan.
struct RoundPlan {
    bool do_finish_loan_return = false;   // the loan return runs first (before the adaptive round ranks)
    bool bt_drain_inc = false;            // the pipe upkeep drain count (a count here is exactly one drain)
    bool bt_drain_upkeep_inc = false;     // the upkeep drain count (only at the job bound)
    bool do_release_kept = false;         // release_kept_own (!keep_own: no read is open)
    int64_t slots_running = 0;            // slots_running_ = running
    bool kv_keep_routed = false;          // kv_keep_routed = running > 1
    bool do_give_back = false;            // give_back_due_ -> pipe_give_back
    int adaptive_branch = 0;              // 0=none, 1=batch_adapt, 2=multi_gpu split
    bool stats_256 = false;               // the 256-window stats trigger (bt_windows >= 256)
    bool stats_2000 = false;              // the 2000-window adapt stats trigger (ba_win % 2000 == 0 && ba_win > 0)
};

/// mode 1 - the adaptive re-plan (after re-capturing ba_join / xq_advance).
struct AdaptiveReplan {
    bool do_ba_join = false;      // ba_join when a job is in flight (batch_adapt branch)
    bool do_xq_advance = false;   // xq_advance when a stage is in progress
    bool copy_trigger = false;    // the 1->2 transition triggers the async post-launch copies
    bool do_xq_round = false;     // a new round at the adapt_every boundary (no stage in progress)
    bool do_adapt = false;        // the multi_gpu layer-split round (adapt_every boundary, nothing pending)
};

/// mode 2 - the pipeline admission reason (EXACT stock order 1 -> 2 -> 3 -> 7 -> 4/5/6).
struct AdmissionReason {
    int why = 0;        // 0=on, 1=no second chain, 2=pictures loaded, 3=a swap in flight, 4=not zero-doorbell,
                        // 5=K/V streamed, 6=a row count's graphs not captured, 7=experts out of VRAM
    int why_v = -1;     // the first failing verifier (k of A0 A1 B0 B1), -1 when none
    int why_r = 0;      // the row count for why=6 (the first R whose graphs are not held)
    bool pipe_ok = false;   // why == 0
};

/// one verifier's held state: zero_doorbell / batch_streamed / batch_rows_held(R) for R=1..max_t.
struct VerifierHeld {
    bool zero_doorbell = false;
    bool batch_streamed = false;
    std::vector<bool> rows_held;   // rows_held[R-1] for R=1..max_t (true = the graphs ARE held)
};

RoundPlan blood_round_plan(bool loan_return_pending, bool pipe_since_upkeep_gt0, bool pipe_since_upkeep_ge_jobs,
                           bool keep_own, bool batch_adapt, bool any_loan_out, bool xq_stage_ne0, bool ba_job,
                           bool pending_empty, bool multi_gpu, bool usage_nonempty, int64_t adapt_every,
                           int64_t ba_win, int64_t bt_windows, int64_t running, bool give_back_due);

AdaptiveReplan blood_adaptive_replan(bool ba_job, int64_t xq_stage, int64_t was_xq_stage, bool pending_empty,
                                     int64_t ba_win, int64_t adapt_every, bool multi_gpu, bool usage_nonempty,
                                     int branch);

AdmissionReason blood_admission_reason(bool pipe_batch_on, int64_t n_stages, bool vision_imgs_any, bool xq_stage_ne0,
                                       bool ba_job, bool pending_nonempty, bool pipe_experts_home, int64_t max_t,
                                       const std::vector<VerifierHeld>& verifiers);

}  // namespace basalt::core::astra_round