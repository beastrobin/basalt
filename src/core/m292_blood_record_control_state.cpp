// src/core/m292_blood_record_control_state.cpp - the M292 Qwen4 verify record control-state open/join
// state machine Blood ABI bridge. Loads blood_m193.dll once, packs each transition's flat input the pure
// Blood m292_record_control_state export expects and hands the next state back. The stock
// decode/verify/record_layer.cpp pre() + record_moe.cpp post() consume it under
// BLOOD_M292_RECORD_CONTROL_STATE=1; a missing DLL or a Blood error leaves ok = false so the consumer
// keeps the stock state machine (safe fallback). Success-only count.
#include "basalt/core/m292_blood_record_control_state.hpp"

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

std::atomic<uint64_t> g_m292_calls{0};
#ifdef _WIN32
typedef uint64_t (*M292Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
M292Fn g_m292 = nullptr;
bool g_m292_tried = false;
bool m292_load(std::string& err) {
    if (g_m292 != nullptr) return true;
    if (g_m292_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_m292_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_M292_RECORD_CONTROL_STATE=1 but blood_m193.dll did not load"; return false; }
    g_m292 = (M292Fn) GetProcAddress(h, "m292_record_control_state");
    if (g_m292 == nullptr) { err = "blood_m193.dll is missing m292_record_control_state"; return false; }
    return true;
}
bool m292_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out) {
    std::string err;
    if (!m292_load(err)) return false;
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_m292(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) { return false; }   // M297: a throwing dispatch is an infra failure -> the consumer's ok-gated stock fallback, not a crash
    if (rc != 0) return false;
    g_m292_calls.fetch_add(1, std::memory_order_relaxed);
    return true;
}
#endif
}  // namespace

namespace basalt::core::m292 {

bool blood_record_control_state_enabled() {
    const char* e = std::getenv("BLOOD_M292_RECORD_CONTROL_STATE");
    return e != nullptr && std::string(e) == "1";
}
uint64_t call_count() { return g_m292_calls.load(std::memory_order_relaxed); }

PreTransitionM blood_pre_transition(uint64_t l, bool comb_def, bool pf_open, bool ple_open, bool lz_open,
                                    uint64_t ring_fork, uint64_t mid_ord, bool pending, bool dec_hc,
                                    bool l_is_1, bool ple_on, bool ple_side, bool lazy_layer, bool mid_ok,
                                    bool pk_ring, bool next_qsa_pf, bool sh_pair, bool dm, bool n_gt_1,
                                    bool tp_sync_null, bool comb_next_l) {
#ifdef _WIN32
    PreTransitionM r;
    std::vector<uint8_t> in(176, 0), out(104, 0);
    wr_u64(in.data(), 0, 0); wr_u64(in.data(), 8, l); wr_u64(in.data(), 16, comb_def ? 1 : 0);
    wr_u64(in.data(), 24, pf_open ? 1 : 0); wr_u64(in.data(), 32, ple_open ? 1 : 0);
    wr_u64(in.data(), 40, lz_open ? 1 : 0); wr_u64(in.data(), 48, ring_fork); wr_u64(in.data(), 56, mid_ord);
    wr_u64(in.data(), 64, pending ? 1 : 0); wr_u64(in.data(), 72, dec_hc ? 1 : 0);
    wr_u64(in.data(), 80, l_is_1 ? 1 : 0); wr_u64(in.data(), 88, ple_on ? 1 : 0);
    wr_u64(in.data(), 96, ple_side ? 1 : 0); wr_u64(in.data(), 104, lazy_layer ? 1 : 0);
    wr_u64(in.data(), 112, mid_ok ? 1 : 0); wr_u64(in.data(), 120, pk_ring ? 1 : 0);
    wr_u64(in.data(), 128, next_qsa_pf ? 1 : 0); wr_u64(in.data(), 136, sh_pair ? 1 : 0);
    wr_u64(in.data(), 144, dm ? 1 : 0); wr_u64(in.data(), 152, n_gt_1 ? 1 : 0);
    wr_u64(in.data(), 160, tp_sync_null ? 1 : 0); wr_u64(in.data(), 168, comb_next_l ? 1 : 0);
    if (!m292_run(in, out)) return r;
    r.ok = true;
    r.comb_def = rd_u64(out.data(), 0);
    r.pf_open = rd_u64(out.data(), 8);
    r.ple_open = rd_u64(out.data(), 16);
    r.lz_open = rd_u64(out.data(), 24);
    r.ring_fork = rd_u64(out.data(), 32);
    r.mid_ord = rd_u64(out.data(), 40);
    r.mid_error = rd_u64(out.data(), 48);
    r.flush_comb = rd_u64(out.data(), 56);
    r.pf_join = rd_u64(out.data(), 64);
    r.ple_join_or_fork = rd_u64(out.data(), 72);
    r.lz_join = rd_u64(out.data(), 80);
    r.sh_gate_late = rd_u64(out.data(), 88);
    r.comb_form = rd_u64(out.data(), 96);
    return r;
#else
    (void) l; (void) comb_def; (void) pf_open; (void) ple_open; (void) lz_open; (void) ring_fork; (void) mid_ord;
    (void) pending; (void) dec_hc; (void) l_is_1; (void) ple_on; (void) ple_side; (void) lazy_layer; (void) mid_ok;
    (void) pk_ring; (void) next_qsa_pf; (void) sh_pair; (void) dm; (void) n_gt_1; (void) tp_sync_null;
    (void) comb_next_l; return {};
#endif
}

PostTransitionM blood_post_transition(bool ring_fork, bool comb_def, bool lz_open_cond, bool comb_next_l) {
#ifdef _WIN32
    PostTransitionM r;
    std::vector<uint8_t> in(40, 0), out(24, 0);
    wr_u64(in.data(), 0, 1); wr_u64(in.data(), 8, ring_fork ? 1 : 0); wr_u64(in.data(), 16, comb_def ? 1 : 0);
    wr_u64(in.data(), 24, lz_open_cond ? 1 : 0); wr_u64(in.data(), 32, comb_next_l ? 1 : 0);
    if (!m292_run(in, out)) return r;
    r.ok = true;
    r.ring_join = rd_u64(out.data(), 0);
    r.lz_open = rd_u64(out.data(), 8);
    r.comb_def = rd_u64(out.data(), 16);
    return r;
#else
    (void) ring_fork; (void) comb_def; (void) lz_open_cond; (void) comb_next_l; return {};
#endif
}

CombNextM blood_comb_next(uint64_t T, uint64_t comb_columns_next, uint64_t le, bool steered_l, bool dec_hc,
                          uint64_t K, uint64_t l) {
#ifdef _WIN32
    CombNextM r;
    std::vector<uint8_t> in(64, 0), out(8, 0);
    wr_u64(in.data(), 0, 2); wr_u64(in.data(), 8, T); wr_u64(in.data(), 16, comb_columns_next);
    wr_u64(in.data(), 24, le); wr_u64(in.data(), 32, steered_l ? 1 : 0); wr_u64(in.data(), 40, dec_hc ? 1 : 0);
    wr_u64(in.data(), 48, K); wr_u64(in.data(), 56, l);
    if (!m292_run(in, out)) return r;
    r.ok = true;
    r.comb_next = rd_u64(out.data(), 0);
    return r;
#else
    (void) T; (void) comb_columns_next; (void) le; (void) steered_l; (void) dec_hc; (void) K; (void) l; return {};
#endif
}

}  // namespace basalt::core::m292