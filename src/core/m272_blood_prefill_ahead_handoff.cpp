// src/core/m272_blood_prefill_ahead_handoff.cpp - the M272 Qwen4exp prefill chunk-level scheduling /
// state-transition Blood ABI bridge. Loads blood_m193.dll once, packs each decision's flat input the pure
// Blood m272_prefill_ahead_handoff export expects and hands the decision back. The stock prefill/ahead.cpp
// copy_ahead + prefill/handoff.cpp finish consume it under BLOOD_M272_PREFILL_AHEAD_HANDOFF=1; a missing
// DLL or a Blood error is fatal (fail closed).
#include "basalt/core/m272_blood_prefill_ahead_handoff.hpp"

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

std::atomic<uint64_t> g_m272_calls{0};
#ifdef _WIN32
typedef uint64_t (*M272Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
M272Fn g_m272 = nullptr;
bool g_m272_tried = false;
bool m272_load(std::string& err) {
    if (g_m272 != nullptr) return true;
    if (g_m272_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_m272_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_M272_PREFILL_AHEAD_HANDOFF=1 but blood_m193.dll did not load"; return false; }
    g_m272 = (M272Fn) GetProcAddress(h, "m272_prefill_ahead_handoff");
    if (g_m272 == nullptr) { err = "blood_m193.dll is missing m272_prefill_ahead_handoff"; return false; }
    return true;
}
bool m272_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    if (!m272_load(err)) return false;
    std::vector<uint8_t> errbuf(512, 0);
    g_m272_calls.fetch_add(1, std::memory_order_relaxed);
    const uint64_t rc = g_m272(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    if (rc != 0) {
        err = std::string((char*) errbuf.data());
        if (err.empty()) err = "Blood prefill ahead/handoff failed";
        return false;
    }
    return true;
}
#endif
}  // namespace

namespace basalt::core::m272 {

bool blood_prefill_ahead_handoff_enabled() {
    const char* e = std::getenv("BLOOD_M272_PREFILL_AHEAD_HANDOFF");
    return e != nullptr && std::string(e) == "1";
}
uint64_t call_count() { return g_m272_calls.load(std::memory_order_relaxed); }

CopyAheadPlanM blood_copy_ahead_plan(int64_t ahead_n, int64_t L, int64_t c_le, int64_t guess_layer,
                                     bool skip_tail, bool qsa_kv_stream, uint64_t n_expert, uint64_t maxt,
                                     uint64_t stage, const int64_t* guess_rows, const int64_t* host_res,
                                     const uint64_t* peer_has, const uint64_t* ring_peer_excl_has,
                                     const uint64_t* src_pinned) {
#ifdef _WIN32
    const uint64_t cap = n_expert < 512 ? n_expert : 512;
    // in: mode@0 ahead_n@8 L@16 c_le@24 guess_layer@32 skip_tail@40 qsa_kv_stream@48 n_expert@56 maxt@64
    //     stage@72 guess_rows_base@80 host_res_base@88 peer_has_base@96 ring_peer_base@104 pinned_base@112
    //     then the flat arrays at 120: guess_rows (cap i64), host_res (cap i64), peer_has (cap u64),
    //     ring_peer_excl_has (cap u64), src_pinned (cap u64).
    const uint64_t in_size = 120 + cap * 8 * 5;
    std::vector<uint8_t> in(in_size, 0);
    std::vector<uint8_t> out(32 + 512 * 8 * 3, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, (uint64_t) ahead_n); wr_u64(in.data(), 16, (uint64_t) L);
    wr_u64(in.data(), 24, (uint64_t) c_le); wr_u64(in.data(), 32, (uint64_t) guess_layer);
    wr_u64(in.data(), 40, skip_tail ? 1 : 0); wr_u64(in.data(), 48, qsa_kv_stream ? 1 : 0);
    wr_u64(in.data(), 56, n_expert); wr_u64(in.data(), 64, maxt); wr_u64(in.data(), 72, stage);
    const uint64_t gr = 120, hr = gr + cap * 8, ph = hr + cap * 8, rp = ph + cap * 8, pn = rp + cap * 8;
    wr_u64(in.data(), 80, gr); wr_u64(in.data(), 88, hr); wr_u64(in.data(), 96, ph);
    wr_u64(in.data(), 104, rp); wr_u64(in.data(), 112, pn);
    for (uint64_t i = 0; i < cap; ++i) {
        wr_u64(in.data(), gr + i * 8, (uint64_t) guess_rows[i]);
        wr_u64(in.data(), hr + i * 8, (uint64_t) host_res[i]);
        wr_u64(in.data(), ph + i * 8, peer_has[i]);
        wr_u64(in.data(), rp + i * 8, ring_peer_excl_has[i]);
        wr_u64(in.data(), pn + i * 8, src_pinned[i]);
    }
    CopyAheadPlanM r;
    if (!m272_run(in, out, err)) return r;
    r.skip = rd_u64(out.data(), 0); r.b = rd_u64(out.data(), 8);
    r.want_count = rd_u64(out.data(), 16); r.n_cand = rd_u64(out.data(), 24);
    r.slot_base = rd_u64(out.data(), 32);
    for (uint64_t i = 0; i < r.n_cand && i < 512; ++i) {
        r.want_expert[i] = rd_u64(out.data(), 40 + i * 8);
        r.want_rows[i] = rd_u64(out.data(), 40 + 512 * 8 + i * 8);
    }
    return r;
#else
    (void) ahead_n; (void) L; (void) c_le; (void) guess_layer; (void) skip_tail; (void) qsa_kv_stream;
    (void) n_expert; (void) maxt; (void) stage; (void) guess_rows; (void) host_res; (void) peer_has;
    (void) ring_peer_excl_has; (void) src_pinned; return {};
#endif
}

FinishStateM blood_finish_state(bool ple_land_ok, bool issuer_joinable, bool wait_issued_ok, uint64_t T,
                                uint64_t D, uint64_t n, uint64_t c0, uint64_t p0, bool next_, bool keep_last_,
                                bool on_chunk, bool on_chunk_needs_rows, bool keep_here, bool keep_here_p0T,
                                uint64_t hand_rows, bool hand_buf_null, uint64_t hand_row_bytes,
                                uint64_t hand_buf_, bool df_taps_empty, uint64_t df_taps_ring_size,
                                uint64_t df_tap_slot_, bool need_rows_in) {
#ifdef _WIN32
    std::vector<uint8_t> in(192, 0), out(64, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, ple_land_ok ? 1 : 0); wr_u64(in.data(), 16, issuer_joinable ? 1 : 0);
    wr_u64(in.data(), 24, wait_issued_ok ? 1 : 0); wr_u64(in.data(), 32, T); wr_u64(in.data(), 40, D);
    wr_u64(in.data(), 48, n); wr_u64(in.data(), 56, c0); wr_u64(in.data(), 64, p0);
    wr_u64(in.data(), 72, next_ ? 1 : 0); wr_u64(in.data(), 80, keep_last_ ? 1 : 0);
    wr_u64(in.data(), 88, on_chunk ? 1 : 0); wr_u64(in.data(), 96, on_chunk_needs_rows ? 1 : 0);
    wr_u64(in.data(), 104, keep_here ? 1 : 0); wr_u64(in.data(), 112, keep_here_p0T ? 1 : 0);
    wr_u64(in.data(), 120, hand_rows); wr_u64(in.data(), 128, hand_buf_null ? 1 : 0);
    wr_u64(in.data(), 136, hand_row_bytes); wr_u64(in.data(), 144, hand_buf_);
    wr_u64(in.data(), 152, df_taps_empty ? 1 : 0); wr_u64(in.data(), 160, df_taps_ring_size);
    wr_u64(in.data(), 168, df_tap_slot_); wr_u64(in.data(), 184, need_rows_in ? 1 : 0);
    FinishStateM r;
    if (!m272_run(in, out, err)) return r;
    r.state = rd_u64(out.data(), 0); r.bf16 = rd_u64(out.data(), 8); r.need_rows = rd_u64(out.data(), 16);
    r.r_widen = rd_u64(out.data(), 24); r.handoff_buf_ok = rd_u64(out.data(), 32);
    r.df_tap_slot_new = rd_u64(out.data(), 40); r.hand_buf_new = rd_u64(out.data(), 48);
    r.async_launch = rd_u64(out.data(), 56);
    return r;
#else
    (void) ple_land_ok; (void) issuer_joinable; (void) wait_issued_ok; (void) T; (void) D; (void) n; (void) c0;
    (void) p0; (void) next_; (void) keep_last_; (void) on_chunk; (void) on_chunk_needs_rows; (void) keep_here;
    (void) keep_here_p0T; (void) hand_rows; (void) hand_buf_null; (void) hand_row_bytes; (void) hand_buf_;
    (void) df_taps_empty; (void) df_taps_ring_size; (void) df_tap_slot_; (void) need_rows_in; return {};
#endif
}

}  // namespace basalt::core::m272