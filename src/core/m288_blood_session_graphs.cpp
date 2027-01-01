// src/core/m288_blood_session_graphs.cpp - the M288 Qwen4 decode session_graphs host scheduling Blood ABI
// bridge. Loads blood_m193.dll once, packs each plan's flat input the pure Blood m288_session_graphs
// export expects and hands the plan back. The stock decode/session_graphs.cpp consumes it under
// BLOOD_M288_SESSION_GRAPHS=1; a missing DLL or a Blood error leaves ok = false so the consumer keeps the
// stock scheduling (safe fallback). Success-only count.
#include "basalt/core/m288_blood_session_graphs.hpp"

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

std::atomic<uint64_t> g_m288_calls{0};
#ifdef _WIN32
typedef uint64_t (*M288Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
M288Fn g_m288 = nullptr;
bool g_m288_tried = false;
bool m288_load(std::string& err) {
    if (g_m288 != nullptr) return true;
    if (g_m288_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_m288_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_M288_SESSION_GRAPHS=1 but blood_m193.dll did not load"; return false; }
    g_m288 = (M288Fn) GetProcAddress(h, "m288_session_graphs");
    if (g_m288 == nullptr) { err = "blood_m193.dll is missing m288_session_graphs"; return false; }
    return true;
}
bool m288_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, size_t expect_out = 0) {
    std::string err;
    if (!m288_load(err)) return false;
    if (expect_out != 0 && out.size() < expect_out) return false;   // M284 sync: truncated output -> ok stays false -> stock
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc;
    try {
        rc = g_m288(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) { return false; }   // M284 sync: a throwing dispatch is an infra failure, not a valid plan
    if (rc != 0) return false;
    g_m288_calls.fetch_add(1, std::memory_order_relaxed);   // success-only: a rejected / failed plan is not counted
    return true;
}
#endif
}  // namespace

namespace basalt::core::m288 {

bool blood_session_graphs_enabled() {
    const char* e = std::getenv("BLOOD_M288_SESSION_GRAPHS");
    return e != nullptr && std::string(e) == "1";
}
uint64_t call_count() { return g_m288_calls.load(std::memory_order_relaxed); }

CapturePlanM blood_capture_plan(uint64_t n_layers, int64_t layer_lo, int64_t layer_hi, bool split,
                                uint64_t qsa_ord0, uint64_t qsa_primary, const uint64_t* qsa) {
#ifdef _WIN32
    CapturePlanM r;
    // header 56 (mode/n_layers/layer_lo/layer_hi/split/qsa_ord0/qsa_primary); qsa[layer]@56+layer*8 for
    // layer in [0, n_layers) (Blood mode 0 indexes qsa by the ABSOLUTE layer).
    const uint64_t nl = n_layers;   // the in buffer is sized by n_layers: blood indexes qsa by the ABSOLUTE
                                    // layer (layer_lo + i < layer_hi <= n_layers), so a 4096 clamp could leave
                                    // the buffer short. n_layers is the model's layer count (bounded).
    std::vector<uint8_t> in(56 + nl * 8, 0), out(40 + 128 * 8 + 16, 0);
    wr_u64(in.data(), 0, 0); wr_u64(in.data(), 8, n_layers); wr_u64(in.data(), 16, (uint64_t) layer_lo);
    wr_u64(in.data(), 24, (uint64_t) layer_hi); wr_u64(in.data(), 32, split ? 1 : 0);
    wr_u64(in.data(), 40, qsa_ord0); wr_u64(in.data(), 48, qsa_primary);
    for (uint64_t i = 0; i < nl; ++i) wr_u64(in.data(), 56 + i * 8, qsa[i]);
    if (!m288_run(in, out, 40 + 128 * 8 + 16)) return r;   // M284 sync: capture_plan expects 1080 out bytes
    r.ok = true;
    r.lo = rd_u64(out.data(), 0);
    r.hi = rd_u64(out.data(), 8);
    r.n = rd_u64(out.data(), 16);
    r.split = rd_u64(out.data(), 24);
    r.qsa_index_final = rd_u64(out.data(), 32);
    for (uint64_t i = 0; i < r.n && i < 128; ++i) r.qst_sel[i] = rd_u64(out.data(), 40 + i * 8);
    r.alloc_preA = rd_u64(out.data(), 1064);
    r.alloc_preP = rd_u64(out.data(), 1072);
    return r;
#else
    (void) n_layers; (void) layer_lo; (void) layer_hi; (void) split; (void) qsa_ord0; (void) qsa_primary;
    (void) qsa; return {};
#endif
}

ReplayPlanM blood_replay_plan(uint64_t variant, bool captured, uint64_t n, uint64_t n_layers, bool posts_null,
                              bool split_captured, bool preA_null, bool preB_null, bool preP0_null,
                              uint64_t k) {
#ifdef _WIN32
    ReplayPlanM r;
    std::vector<uint8_t> in(88, 0), out(40 + 128 * 8, 0);
    wr_u64(in.data(), 0, 1); wr_u64(in.data(), 8, variant); wr_u64(in.data(), 16, captured ? 1 : 0);
    wr_u64(in.data(), 24, n); wr_u64(in.data(), 32, n_layers); wr_u64(in.data(), 40, posts_null ? 1 : 0);
    wr_u64(in.data(), 48, split_captured ? 1 : 0); wr_u64(in.data(), 56, preA_null ? 1 : 0);
    wr_u64(in.data(), 64, preB_null ? 1 : 0); wr_u64(in.data(), 72, preP0_null ? 1 : 0);
    wr_u64(in.data(), 80, k);
    if (!m288_run(in, out, 40 + 128 * 8)) return r;   // M284 sync: replay_plan expects 1064 out bytes
    r.ok = true;
    r.plan_ok = rd_u64(out.data(), 0);
    r.guard_fail = rd_u64(out.data(), 8);
    r.events_per_layer = rd_u64(out.data(), 16);
    r.k_valid = rd_u64(out.data(), 24);
    r.prefix_uses_execs = rd_u64(out.data(), 32);
    const uint64_t nc = n < 128 ? n : 128;
    for (uint64_t i = 0; i < nc; ++i) r.graph_sel[i] = rd_u64(out.data(), 40 + i * 8);
    return r;
#else
    (void) variant; (void) captured; (void) n; (void) n_layers; (void) posts_null; (void) split_captured;
    (void) preA_null; (void) preB_null; (void) preP0_null; (void) k; return {};
#endif
}

FreePlanM blood_free_plan(bool has_execs, bool has_posts, bool has_preA, bool has_preB, uint64_t preP_null_mask) {
#ifdef _WIN32
    FreePlanM r;
    std::vector<uint8_t> in(48, 0), out(56, 0);
    wr_u64(in.data(), 0, 2); wr_u64(in.data(), 8, has_execs ? 1 : 0); wr_u64(in.data(), 16, has_posts ? 1 : 0);
    wr_u64(in.data(), 24, has_preA ? 1 : 0); wr_u64(in.data(), 32, has_preB ? 1 : 0);
    wr_u64(in.data(), 40, preP_null_mask);
    if (!m288_run(in, out, 56)) return r;   // M284 sync: free_plan expects 56 out bytes
    r.ok = true;
    r.free_execs = rd_u64(out.data(), 0);
    r.free_posts = rd_u64(out.data(), 8);
    r.free_preA = rd_u64(out.data(), 16);
    r.free_preB = rd_u64(out.data(), 24);
    r.preP_free = rd_u64(out.data(), 32);
    r.reset_n = rd_u64(out.data(), 40);
    r.reset_captured = rd_u64(out.data(), 48);
    return r;
#else
    (void) has_execs; (void) has_posts; (void) has_preA; (void) has_preB; (void) preP_null_mask; return {};
#endif
}

}  // namespace basalt::core::m288