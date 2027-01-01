// src/core/m275_blood_prefill_lifecycle.cpp - the M275 Qwen4exp prefill Run-level lifecycle Blood ABI
// bridge. Loads blood_m193.dll once, packs each decision's flat input the pure Blood m275_prefill_lifecycle
// export expects and hands the decision back. The stock prefill/lifecycle.cpp init() / release() /
// reset() / set_session() consume it under BLOOD_M275_PREFILL_LIFECYCLE=1; a missing DLL or a Blood error
// is fatal (fail closed).
#include "basalt/core/m275_blood_prefill_lifecycle.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>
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

std::atomic<uint64_t> g_m275_calls{0};
#ifdef _WIN32
typedef uint64_t (*M275Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
M275Fn g_m275 = nullptr;
bool g_m275_tried = false;
bool m275_load(std::string& err) {
    if (g_m275 != nullptr) return true;
    if (g_m275_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_m275_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_M275_PREFILL_LIFECYCLE=1 but blood_m193.dll did not load"; return false; }
    g_m275 = (M275Fn) GetProcAddress(h, "m275_prefill_lifecycle");
    if (g_m275 == nullptr) { err = "blood_m193.dll is missing m275_prefill_lifecycle"; return false; }
    return true;
}
bool m275_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    if (!m275_load(err)) return false;
    std::vector<uint8_t> errbuf(512, 0);
    g_m275_calls.fetch_add(1, std::memory_order_relaxed);
    const uint64_t rc = g_m275(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    if (rc != 0) {
        err = std::string((char*) errbuf.data());
        if (err.empty()) err = "Blood prefill lifecycle failed";
        return false;
    }
    return true;
}
#endif
}  // namespace

namespace basalt::core::m275 {

bool blood_prefill_lifecycle_enabled() {
    const char* e = std::getenv("BLOOD_M275_PREFILL_LIFECYCLE");
    return e != nullptr && std::string(e) == "1";
}
uint64_t call_count() { return g_m275_calls.load(std::memory_order_relaxed); }

InitPlanM blood_init_plan(uint64_t n_embd, uint64_t hc, uint64_t hc_lr, bool dense, uint64_t n_expert,
                          uint64_t k, uint64_t N, uint64_t HC, uint64_t LR, uint64_t K, int64_t stage_le_,
                          int64_t stage_lb_, int64_t n_layers, bool next_, bool hand0_null, bool tok_dev_null,
                          bool stager_null, uint64_t grp_n, uint64_t need, bool ple_cond, bool guess_host_null,
                          bool kv_mode1) {
#ifdef _WIN32
    std::vector<uint8_t> in(208, 0), out(88, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, n_embd); wr_u64(in.data(), 16, hc); wr_u64(in.data(), 24, hc_lr);
    wr_u64(in.data(), 32, dense ? 1 : 0); wr_u64(in.data(), 40, n_expert); wr_u64(in.data(), 48, k);
    wr_u64(in.data(), 56, N); wr_u64(in.data(), 64, HC); wr_u64(in.data(), 72, LR); wr_u64(in.data(), 80, K);
    wr_u64(in.data(), 88, (uint64_t) stage_le_); wr_u64(in.data(), 96, (uint64_t) stage_lb_);
    wr_u64(in.data(), 104, (uint64_t) n_layers); wr_u64(in.data(), 112, next_ ? 1 : 0);
    wr_u64(in.data(), 120, hand0_null ? 1 : 0); wr_u64(in.data(), 128, 0); wr_u64(in.data(), 136, 0);
    wr_u64(in.data(), 144, 0); wr_u64(in.data(), 152, tok_dev_null ? 1 : 0); wr_u64(in.data(), 160, stager_null ? 1 : 0);
    wr_u64(in.data(), 168, grp_n); wr_u64(in.data(), 176, need); wr_u64(in.data(), 184, ple_cond ? 1 : 0);
    wr_u64(in.data(), 192, guess_host_null ? 1 : 0); wr_u64(in.data(), 200, kv_mode1 ? 1 : 0);
    InitPlanM r;
    if (!m275_run(in, out, err)) return r;
    r.geometry_ok = rd_u64(out.data(), 0); r.stage_ok = rd_u64(out.data(), 8); r.proceed = rd_u64(out.data(), 16);
    r.needs_handoff = rd_u64(out.data(), 24); r.tok_dev_alloc = rd_u64(out.data(), 32);
    r.stager_init = rd_u64(out.data(), 40); r.grp_realloc = rd_u64(out.data(), 48); r.ple_rows = rd_u64(out.data(), 56);
    r.guess_alloc = rd_u64(out.data(), 64); r.kv_ident = rd_u64(out.data(), 72); r.stage_le_eff = rd_u64(out.data(), 80);
    return r;
#else
    (void) n_embd; (void) hc; (void) hc_lr; (void) dense; (void) n_expert; (void) k; (void) N; (void) HC;
    (void) LR; (void) K; (void) stage_le_; (void) stage_lb_; (void) n_layers; (void) next_; (void) hand0_null;
    (void) tok_dev_null; (void) stager_null; (void) grp_n; (void) need; (void) ple_cond; (void) guess_host_null;
    (void) kv_mode1; return {};
#endif
}

ReleasePlanM blood_release_plan(bool warm_pending, bool hand0, bool hand1, bool copied_used, bool ple_emb_host,
                                bool ple_copied_go, bool copy, bool history_copy, bool stage_events,
                                bool grp_host, bool cpu_rows, bool cpu_s, bool ahead_ev, bool guess_host,
                                bool owned_nonempty) {
#ifdef _WIN32
    std::vector<uint8_t> in(128, 0), out(128, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, warm_pending ? 1 : 0); wr_u64(in.data(), 16, hand0 ? 1 : 0); wr_u64(in.data(), 24, hand1 ? 1 : 0);
    wr_u64(in.data(), 32, copied_used ? 1 : 0); wr_u64(in.data(), 40, ple_emb_host ? 1 : 0);
    wr_u64(in.data(), 48, ple_copied_go ? 1 : 0); wr_u64(in.data(), 56, copy ? 1 : 0);
    wr_u64(in.data(), 64, history_copy ? 1 : 0); wr_u64(in.data(), 72, stage_events ? 1 : 0);
    wr_u64(in.data(), 80, grp_host ? 1 : 0); wr_u64(in.data(), 88, cpu_rows ? 1 : 0); wr_u64(in.data(), 96, cpu_s ? 1 : 0);
    wr_u64(in.data(), 104, ahead_ev ? 1 : 0); wr_u64(in.data(), 112, guess_host ? 1 : 0);
    wr_u64(in.data(), 120, owned_nonempty ? 1 : 0);
    ReleasePlanM r;
    if (!m275_run(in, out, err)) return r;
    r.stop_warm = rd_u64(out.data(), 0); r.wait_fut = rd_u64(out.data(), 8); r.sync_streams = rd_u64(out.data(), 16);
    r.free_hand = rd_u64(out.data(), 24); r.destroy_ring_events = rd_u64(out.data(), 32);
    r.free_ple = rd_u64(out.data(), 40); r.destroy_ple_events = rd_u64(out.data(), 48);
    r.destroy_copy = rd_u64(out.data(), 56); r.destroy_history = rd_u64(out.data(), 64);
    r.destroy_stage_events = rd_u64(out.data(), 72); r.free_grp = rd_u64(out.data(), 80);
    r.free_cpu_rows = rd_u64(out.data(), 88); r.destroy_cpu_s = rd_u64(out.data(), 96);
    r.destroy_ahead_ev = rd_u64(out.data(), 104); r.free_guess = rd_u64(out.data(), 112);
    r.free_owned = rd_u64(out.data(), 120);
    return r;
#else
    (void) warm_pending; (void) hand0; (void) hand1; (void) copied_used; (void) ple_emb_host; (void) ple_copied_go;
    (void) copy; (void) history_copy; (void) stage_events; (void) grp_host; (void) cpu_rows; (void) cpu_s;
    (void) ahead_ev; (void) guess_host; (void) owned_nonempty; return {};
#endif
}

LifecycleM blood_lifecycle_transition(uint64_t operation, bool impl_valid, bool warm_pending, bool init_done) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, operation); wr_u64(in.data(), 16, impl_valid ? 1 : 0);
    wr_u64(in.data(), 24, warm_pending ? 1 : 0); wr_u64(in.data(), 32, init_done ? 1 : 0);
    LifecycleM r;
    if (!m275_run(in, out, err)) return r;
    r.new_state = rd_u64(out.data(), 0); r.actions = rd_u64(out.data(), 8);
    return r;
#else
    (void) operation; (void) impl_valid; (void) warm_pending; (void) init_done; return {};
#endif
}

}  // namespace basalt::core::m275