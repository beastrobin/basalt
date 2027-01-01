// src/core/astra_round_begin_host.cpp - the Astra P0 (M325) qwen4exp Engine::round_begin phased host scheduling
// Blood ABI bridge. Loads blood_m193.dll once, packs the flat input the pure Blood astra_round_begin_host export
// expects (mode 0 the round phase plan / mode 1 the adaptive re-plan after re-capturing ba_join / xq_advance /
// mode 2 the pipeline admission reason 1 -> 2 -> 3 -> 7 -> 4/5/6) and hands the decision back. The stock
// batch.cpp Engine::round_begin consumes it under BLOOD_ASTRA_ROUND_BEGIN=1; a missing DLL or a Blood error falls
// back to stock (safe).
#include "basalt/core/astra_round_begin_host.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace {
void wr_u64(uint8_t* b, size_t off, uint64_t v) { memcpy(b + off, &v, 8); }
uint64_t rd_u64(const uint8_t* b, size_t off) { uint64_t v = 0; memcpy(&v, b + off, 8); return v; }
int64_t rd_i64(const uint8_t* b, size_t off) { return (int64_t) rd_u64(b, off); }

std::atomic<uint64_t> g_rb_calls{0};
thread_local basalt::core::astra_round::AstraP0Status g_rb_status = basalt::core::astra_round::AstraP0Status::Ok;

// M331 (Luna's second defect): the env check rb_run uses to gate the success-only count. Mirrors
// blood_m325_enabled() (BLOOD_ASTRA_ROUND_BEGIN == "1") but lives in this anonymous namespace so rb_run
// (defined above blood_m325_enabled) can call it. g_rb_calls is the m325_round_calls counter.
bool rb_env_enabled() {
    const char* e = std::getenv("BLOOD_ASTRA_ROUND_BEGIN");
    return e != nullptr && std::string(e) == "1";
}

#ifdef _WIN32
typedef uint64_t (*RbFn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
RbFn g_rb = nullptr;
bool g_rb_tried = false;
bool rb_load(std::string& err) {
    if (g_rb != nullptr) return true;
    if (g_rb_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_rb_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_ASTRA_ROUND_BEGIN=1 but blood_m193.dll did not load"; return false; }
    g_rb = (RbFn) GetProcAddress(h, "astra_round_begin_host");
    if (g_rb == nullptr) { err = "blood_m193.dll is missing astra_round_begin_host"; return false; }
    return true;
}
bool rb_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    using basalt::core::astra_round::AstraP0Status;
    if (!rb_load(err)) { g_rb_status = AstraP0Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_rb(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_rb_status = AstraP0Status::Exc; err = "Blood astra-round dispatch threw"; return false;
    }
    if (rc == 0) {
        g_rb_status = AstraP0Status::Ok;
        // M331 (Luna's second defect): count the dispatch ONLY when BLOOD_ASTRA_ROUND_BEGIN is actually
        // enabled. The old code counted every successful dispatch regardless of env, so OFF was still
        // counted (m325_round_calls > 0 with the flag off). g_rb_calls is the m325_round_calls counter.
        if (rb_env_enabled()) g_rb_calls.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    err.assign((char*) errbuf.data());
    if (rc == 2) {
        if (err.empty()) err = "Blood astra-round typed unsupported";
        g_rb_status = AstraP0Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood astra-round plan failed";
    g_rb_status = AstraP0Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::astra_round {

bool blood_m325_enabled() {
    const char* e = std::getenv("BLOOD_ASTRA_ROUND_BEGIN");
    return e != nullptr && std::string(e) == "1";
}
AstraP0Status last_status() { return g_rb_status; }
uint64_t call_count() { return g_rb_calls.load(std::memory_order_relaxed); }

RoundPlan blood_round_plan(bool loan_return_pending, bool pipe_since_upkeep_gt0, bool pipe_since_upkeep_ge_jobs,
                           bool keep_own, bool batch_adapt, bool any_loan_out, bool xq_stage_ne0, bool ba_job,
                           bool pending_empty, bool multi_gpu, bool usage_nonempty, int64_t adapt_every,
                           int64_t ba_win, int64_t bt_windows, int64_t running, bool give_back_due) {
    RoundPlan p;
#ifdef _WIN32
    std::vector<uint8_t> in(136, 0), out(80, 0);
    wr_u64(in.data(), 0, 0);                        // mode 0
    wr_u64(in.data(), 8, loan_return_pending ? 1 : 0);
    wr_u64(in.data(), 16, pipe_since_upkeep_gt0 ? 1 : 0);
    wr_u64(in.data(), 24, pipe_since_upkeep_ge_jobs ? 1 : 0);
    wr_u64(in.data(), 32, keep_own ? 1 : 0);
    wr_u64(in.data(), 40, batch_adapt ? 1 : 0);
    wr_u64(in.data(), 48, any_loan_out ? 1 : 0);
    wr_u64(in.data(), 56, xq_stage_ne0 ? 1 : 0);
    wr_u64(in.data(), 64, ba_job ? 1 : 0);
    wr_u64(in.data(), 72, pending_empty ? 1 : 0);
    wr_u64(in.data(), 80, multi_gpu ? 1 : 0);
    wr_u64(in.data(), 88, usage_nonempty ? 1 : 0);
    wr_u64(in.data(), 96, (uint64_t) adapt_every);
    wr_u64(in.data(), 104, (uint64_t) ba_win);
    wr_u64(in.data(), 112, (uint64_t) bt_windows);
    wr_u64(in.data(), 120, (uint64_t) running);
    wr_u64(in.data(), 128, give_back_due ? 1 : 0);
    std::string err;
    if (!rb_run(in, out, err)) return p;            // failure -> the consumer falls back to stock
    p.do_finish_loan_return = rd_u64(out.data(), 0) != 0;
    p.bt_drain_inc = rd_u64(out.data(), 8) != 0;
    p.bt_drain_upkeep_inc = rd_u64(out.data(), 16) != 0;
    p.do_release_kept = rd_u64(out.data(), 24) != 0;
    p.slots_running = rd_i64(out.data(), 32);
    p.kv_keep_routed = rd_u64(out.data(), 40) != 0;
    p.do_give_back = rd_u64(out.data(), 48) != 0;
    p.adaptive_branch = (int) rd_i64(out.data(), 56);
    p.stats_256 = rd_u64(out.data(), 64) != 0;
    p.stats_2000 = rd_u64(out.data(), 72) != 0;
    return p;
#else
    (void) loan_return_pending; (void) pipe_since_upkeep_gt0; (void) pipe_since_upkeep_ge_jobs; (void) keep_own;
    (void) batch_adapt; (void) any_loan_out; (void) xq_stage_ne0; (void) ba_job; (void) pending_empty; (void) multi_gpu;
    (void) usage_nonempty; (void) adapt_every; (void) ba_win; (void) bt_windows; (void) running; (void) give_back_due;
    return p;
#endif
}

AdaptiveReplan blood_adaptive_replan(bool ba_job, int64_t xq_stage, int64_t was_xq_stage, bool pending_empty,
                                     int64_t ba_win, int64_t adapt_every, bool multi_gpu, bool usage_nonempty,
                                     int branch) {
    AdaptiveReplan r;
#ifdef _WIN32
    std::vector<uint8_t> in(80, 0), out(48, 0);
    wr_u64(in.data(), 0, 1);                        // mode 1
    wr_u64(in.data(), 8, ba_job ? 1 : 0);
    wr_u64(in.data(), 16, (uint64_t) xq_stage);
    wr_u64(in.data(), 24, (uint64_t) was_xq_stage);
    wr_u64(in.data(), 32, pending_empty ? 1 : 0);
    wr_u64(in.data(), 40, (uint64_t) ba_win);
    wr_u64(in.data(), 48, (uint64_t) adapt_every);
    wr_u64(in.data(), 56, multi_gpu ? 1 : 0);
    wr_u64(in.data(), 64, usage_nonempty ? 1 : 0);
    wr_u64(in.data(), 72, (uint64_t) branch);
    std::string err;
    if (!rb_run(in, out, err)) return r;
    r.do_ba_join = rd_u64(out.data(), 0) != 0;
    r.do_xq_advance = rd_u64(out.data(), 8) != 0;
    r.copy_trigger = rd_u64(out.data(), 16) != 0;
    r.do_xq_round = rd_u64(out.data(), 24) != 0;
    r.do_adapt = rd_u64(out.data(), 32) != 0;
    return r;
#else
    (void) ba_job; (void) xq_stage; (void) was_xq_stage; (void) pending_empty; (void) ba_win; (void) adapt_every;
    (void) multi_gpu; (void) usage_nonempty; (void) branch;
    return r;
#endif
}

AdmissionReason blood_admission_reason(bool pipe_batch_on, int64_t n_stages, bool vision_imgs_any, bool xq_stage_ne0,
                                       bool ba_job, bool pending_nonempty, bool pipe_experts_home, int64_t max_t,
                                       const std::vector<VerifierHeld>& verifiers) {
    AdmissionReason a;
#ifdef _WIN32
    // the verifier data: per verifier k=0..3 a stride of 16 + max_t*8 = [zero_doorbell, batch_streamed,
    // batch_rows_held[1..=max_t]] (each u64). The stock loops k=0..3 (vs[4] = {A0 A1 B0 B1}).
    const size_t stride = (size_t) 16 + (size_t) max_t * 8;
    std::vector<uint8_t> in(80 + stride * 4, 0), out(32, 0);
    wr_u64(in.data(), 0, 2);                        // mode 2
    wr_u64(in.data(), 8, pipe_batch_on ? 1 : 0);
    wr_u64(in.data(), 16, (uint64_t) n_stages);
    wr_u64(in.data(), 24, vision_imgs_any ? 1 : 0);
    wr_u64(in.data(), 32, xq_stage_ne0 ? 1 : 0);
    wr_u64(in.data(), 40, ba_job ? 1 : 0);
    wr_u64(in.data(), 48, pending_nonempty ? 1 : 0);
    wr_u64(in.data(), 56, pipe_experts_home ? 1 : 0);
    wr_u64(in.data(), 64, (uint64_t) max_t);
    wr_u64(in.data(), 72, 80);                      // verifier_off
    for (size_t k = 0; k < 4; ++k) {
        size_t base = 80 + k * stride;
        wr_u64(in.data(), base, (k < verifiers.size() && verifiers[k].zero_doorbell) ? 1 : 0);
        wr_u64(in.data(), base + 8, (k < verifiers.size() && verifiers[k].batch_streamed) ? 1 : 0);
        for (int64_t r = 1; r <= max_t; ++r) {
            bool held = (k < verifiers.size() && (size_t) r <= verifiers[k].rows_held.size() && verifiers[k].rows_held[(size_t) r - 1]);
            wr_u64(in.data(), base + 16 + (size_t)(r - 1) * 8, held ? 1 : 0);
        }
    }
    std::string err;
    if (!rb_run(in, out, err)) { a.why = 0; a.why_v = -1; a.why_r = 0; a.pipe_ok = true; return a; }
    a.why = (int) rd_i64(out.data(), 0);
    uint64_t wv = rd_u64(out.data(), 8);
    a.why_v = (wv == 18446744073709551615ull) ? -1 : (int) wv;   // u64 max -> -1 (none)
    a.why_r = (int) rd_i64(out.data(), 16);
    a.pipe_ok = rd_u64(out.data(), 24) != 0;
    return a;
#else
    (void) pipe_batch_on; (void) n_stages; (void) vision_imgs_any; (void) xq_stage_ne0; (void) ba_job;
    (void) pending_nonempty; (void) pipe_experts_home; (void) max_t; (void) verifiers;
    return a;
#endif
}

}  // namespace basalt::core::astra_round