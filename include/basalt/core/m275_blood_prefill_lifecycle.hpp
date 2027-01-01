#pragma once
// M275: the Qwen4exp prefill Run-level host lifecycle / state transition in pure Blood
// (blood_m193.dll m275_prefill_lifecycle), consumed by the stock prefill/lifecycle.cpp init() /
// release() / reset() / set_session() under BLOOD_M275_PREFILL_LIFECYCLE=1. Blood plans the decision from
// the explicit current state; C executes the actual side effects (the cudaMalloc / cudaFreeHost /
// cudaStream / cudaEvent / stager / gemm / carve) and commits only the legal result.
#include <cstdint>
#include <string>

namespace basalt::core::m275 {

/// True when BLOOD_M275_PREFILL_LIFECYCLE=1. Default off keeps the stock C++ lifecycle.
bool blood_prefill_lifecycle_enabled();

/// mode 0: init()'s legality (geometry / stage) + which buffers / events to allocate.
struct InitPlanM {
    uint64_t geometry_ok = 0, stage_ok = 0, proceed = 0, needs_handoff = 0, tok_dev_alloc = 0,
               stager_init = 0, grp_realloc = 0, ple_rows = 0, guess_alloc = 0, kv_ident = 0, stage_le_eff = 0;
};
InitPlanM blood_init_plan(uint64_t n_embd, uint64_t hc, uint64_t hc_lr, bool dense, uint64_t n_expert,
                          uint64_t k, uint64_t N, uint64_t HC, uint64_t LR, uint64_t K, int64_t stage_le_,
                          int64_t stage_lb_, int64_t n_layers, bool next_, bool hand0_null, bool tok_dev_null,
                          bool stager_null, uint64_t grp_n, uint64_t need, bool ple_cond, bool guess_host_null,
                          bool kv_mode1);

/// mode 1: release()'s cleanup sequence (which resources to free / destroy).
struct ReleasePlanM {
    uint64_t stop_warm = 0, wait_fut = 0, sync_streams = 0, free_hand = 0, destroy_ring_events = 0,
               free_ple = 0, destroy_ple_events = 0, destroy_copy = 0, destroy_history = 0,
               destroy_stage_events = 0, free_grp = 0, free_cpu_rows = 0, destroy_cpu_s = 0,
               destroy_ahead_ev = 0, free_guess = 0, free_owned = 0;
};
ReleasePlanM blood_release_plan(bool warm_pending, bool hand0, bool hand1, bool copied_used, bool ple_emb_host,
                                bool ple_copied_go, bool copy, bool history_copy, bool stage_events,
                                bool grp_host, bool cpu_rows, bool cpu_s, bool ahead_ev, bool guess_host,
                                bool owned_nonempty);

/// mode 2: the lifecycle state transition (construct / init / release / reset / set_session).
struct LifecycleM { uint64_t new_state = 0, actions = 0; };   // state 0 constructed / 1 initialized / 2 released.
LifecycleM blood_lifecycle_transition(uint64_t operation, bool impl_valid, bool warm_pending, bool init_done);

/// How many times the Blood prefill lifecycle policy ran.
uint64_t call_count();

}  // namespace basalt::core::m275