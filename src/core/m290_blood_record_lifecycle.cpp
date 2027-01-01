// src/core/m290_blood_record_lifecycle.cpp - the M290 Qwen4 verify record lifecycle host planning Blood
// ABI bridge. Loads blood_m193.dll once, packs each plan's flat input the pure Blood m290_record_lifecycle
// export expects and hands the plan back. The stock decode/verify/record*.cpp consumes it under
// BLOOD_M290_RECORD_LIFECYCLE=1; a missing DLL or a Blood error leaves ok = false so the consumer keeps
// the stock lifecycle (safe fallback). Success-only count.
#include "basalt/core/m290_blood_record_lifecycle.hpp"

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

std::atomic<uint64_t> g_m290_calls{0};
#ifdef _WIN32
typedef uint64_t (*M290Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
M290Fn g_m290 = nullptr;
bool g_m290_tried = false;
bool m290_load(std::string& err) {
    if (g_m290 != nullptr) return true;
    if (g_m290_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_m290_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_M290_RECORD_LIFECYCLE=1 but blood_m193.dll did not load"; return false; }
    g_m290 = (M290Fn) GetProcAddress(h, "m290_record_lifecycle");
    if (g_m290 == nullptr) { err = "blood_m193.dll is missing m290_record_lifecycle"; return false; }
    return true;
}
bool m290_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, size_t expect_out = 0) {
    std::string err;
    if (!m290_load(err)) return false;
    if (expect_out != 0 && out.size() < expect_out) return false;   // M284 sync: truncated output -> ok stays false -> stock
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc;
    try {
        rc = g_m290(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) { return false; }   // M284 sync: a throwing dispatch is an infra failure, not a valid plan
    if (rc != 0) return false;
    g_m290_calls.fetch_add(1, std::memory_order_relaxed);   // success-only: a rejected / failed plan is not counted
    return true;
}
#endif
}  // namespace

namespace basalt::core::m290 {

bool blood_record_lifecycle_enabled() {
    const char* e = std::getenv("BLOOD_M290_RECORD_LIFECYCLE");
    return e != nullptr && std::string(e) == "1";
}
uint64_t call_count() { return g_m290_calls.load(std::memory_order_relaxed); }

RunLifecyclePlanM blood_run_lifecycle_plan(uint64_t T, uint64_t n_layers, uint64_t lb, uint64_t le,
                                           bool head_loaded, bool tp_head_w, bool steered_last, bool lz_open,
                                           bool batch_rec, bool has_next, bool next_m_flag, bool df_taps_event,
                                           bool df_layers_empty, bool df_layers_has_last, bool cs_is_main,
                                           uint64_t HC, uint64_t N) {
#ifdef _WIN32
    RunLifecyclePlanM r;
    std::vector<uint8_t> in(144, 0), out(88, 0);
    wr_u64(in.data(), 0, 0); wr_u64(in.data(), 8, T); wr_u64(in.data(), 16, n_layers); wr_u64(in.data(), 24, lb);
    wr_u64(in.data(), 32, le); wr_u64(in.data(), 40, head_loaded ? 1 : 0); wr_u64(in.data(), 48, tp_head_w ? 1 : 0);
    wr_u64(in.data(), 56, steered_last ? 1 : 0); wr_u64(in.data(), 64, lz_open ? 1 : 0);
    wr_u64(in.data(), 72, batch_rec ? 1 : 0); wr_u64(in.data(), 80, has_next ? 1 : 0);
    wr_u64(in.data(), 88, next_m_flag ? 1 : 0); wr_u64(in.data(), 96, df_taps_event ? 1 : 0);
    wr_u64(in.data(), 104, df_layers_empty ? 1 : 0); wr_u64(in.data(), 112, df_layers_has_last ? 1 : 0);
    wr_u64(in.data(), 120, cs_is_main ? 1 : 0); wr_u64(in.data(), 128, HC); wr_u64(in.data(), 136, N);
    if (!m290_run(in, out, 88)) return r;   // M284 sync: run_lifecycle_plan expects 88 out bytes
    r.ok = true;
    r.fuse_head_gr = rd_u64(out.data(), 0);
    r.post_count = rd_u64(out.data(), 8);
    r.pre_count = rd_u64(out.data(), 16);
    r.lz_join = rd_u64(out.data(), 24);
    r.handoff = rd_u64(out.data(), 32);
    r.copy_R = rd_u64(out.data(), 40);
    r.copy_bo = rd_u64(out.data(), 48);
    r.copy_inj2 = rd_u64(out.data(), 56);
    r.signal_flag = rd_u64(out.data(), 64);
    r.df_taps = rd_u64(out.data(), 72);
    r.terminal = rd_u64(out.data(), 80);
    return r;
#else
    (void) T; (void) n_layers; (void) lb; (void) le; (void) head_loaded; (void) tp_head_w; (void) steered_last;
    (void) lz_open; (void) batch_rec; (void) has_next; (void) next_m_flag; (void) df_taps_event;
    (void) df_layers_empty; (void) df_layers_has_last; (void) cs_is_main; (void) HC; (void) N; return {};
#endif
}

LayerMappingPlanM blood_layer_mapping_plan(uint64_t n_layers, uint64_t lb, uint64_t le, bool lazy_on,
                                           bool batch_rec, bool cs_is_main, bool dm, const uint64_t* is_qsa) {
#ifdef _WIN32
    LayerMappingPlanM r;
    // header 72 (mode/n_layers/lb/le/lazy_on/batch_rec/cs_is_main/dm + a gap); is_qsa[layer]@72+layer*8.
    const uint64_t nl = n_layers < 128 ? n_layers : 128;
    std::vector<uint8_t> in(72 + 128 * 8, 0), out(16 + 256 * 8, 0);
    wr_u64(in.data(), 0, 1); wr_u64(in.data(), 8, n_layers); wr_u64(in.data(), 16, lb); wr_u64(in.data(), 24, le);
    wr_u64(in.data(), 32, lazy_on ? 1 : 0); wr_u64(in.data(), 40, batch_rec ? 1 : 0);
    wr_u64(in.data(), 48, cs_is_main ? 1 : 0); wr_u64(in.data(), 56, dm ? 1 : 0);
    for (uint64_t i = 0; i < nl; ++i) wr_u64(in.data(), 72 + i * 8, is_qsa[i]);
    if (!m290_run(in, out, 16 + 256 * 8)) return r;   // M284 sync: layer_mapping_plan expects 2064 out bytes
    r.ok = true;
    r.gdn_first = (int64_t) rd_u64(out.data(), 0);
    r.lazy = rd_u64(out.data(), 8);
    for (uint64_t i = 0; i < nl; ++i) r.gdn_idx[i] = (int64_t) rd_u64(out.data(), 16 + i * 8);
    for (uint64_t i = 0; i < nl; ++i) r.qsa_idx[i] = (int64_t) rd_u64(out.data(), 16 + 128 * 8 + i * 8);
    return r;
#else
    (void) n_layers; (void) lb; (void) le; (void) lazy_on; (void) batch_rec; (void) cs_is_main; (void) dm;
    (void) is_qsa; return {};
#endif
}

DispatchPlanM blood_dispatch_plan(bool hc_fused_supported, bool dense, bool shape_flash, bool shape_a3b,
                                  bool pdl_rec, bool prof_on, bool pdl2_requested, bool batch_rec,
                                  uint64_t adapted_flag, uint64_t adapter_ge0, bool tail_on, uint64_t T,
                                  uint64_t dm_rows, bool batch_tail) {
#ifdef _WIN32
    DispatchPlanM r;
    std::vector<uint8_t> in(120, 0), out(40, 0);
    wr_u64(in.data(), 0, 2); wr_u64(in.data(), 8, hc_fused_supported ? 1 : 0); wr_u64(in.data(), 16, dense ? 1 : 0);
    wr_u64(in.data(), 24, shape_flash ? 1 : 0); wr_u64(in.data(), 32, shape_a3b ? 1 : 0);
    wr_u64(in.data(), 40, pdl_rec ? 1 : 0); wr_u64(in.data(), 48, prof_on ? 1 : 0);
    wr_u64(in.data(), 56, pdl2_requested ? 1 : 0); wr_u64(in.data(), 64, batch_rec ? 1 : 0);
    wr_u64(in.data(), 72, adapted_flag); wr_u64(in.data(), 80, adapter_ge0); wr_u64(in.data(), 88, tail_on ? 1 : 0);
    wr_u64(in.data(), 96, T); wr_u64(in.data(), 104, dm_rows); wr_u64(in.data(), 112, batch_tail ? 1 : 0);
    if (!m290_run(in, out, 40)) return r;   // M284 sync: dispatch_plan expects 40 out bytes
    r.ok = true;
    r.dec_hc = rd_u64(out.data(), 0);
    r.pdl = rd_u64(out.data(), 8);
    r.pdl2 = rd_u64(out.data(), 16);
    r.adapted = rd_u64(out.data(), 24);
    r.dm = rd_u64(out.data(), 32);
    return r;
#else
    (void) hc_fused_supported; (void) dense; (void) shape_flash; (void) shape_a3b; (void) pdl_rec; (void) prof_on;
    (void) pdl2_requested; (void) batch_rec; (void) adapted_flag; (void) adapter_ge0; (void) tail_on; (void) T;
    (void) dm_rows; (void) batch_tail; return {};
#endif
}

}  // namespace basalt::core::m290