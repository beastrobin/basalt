// src/core/m264_blood_qwen4_stage_plan.cpp - the M264 Qwen4exp staging / MMQ / STQ / scratch-sizing Blood
// ABI bridge. Loads blood_m193.dll once, packs each decision's flat input the pure Blood
// m264_qwen4_stage_plan export expects and hands the decision back. The stock prefill::detail
// (layout.cpp + staging.hpp) consumes it under BLOOD_M264_QWEN4_STAGE_PLAN=1; a missing DLL or a Blood
// error is fatal (fail closed).
#include "basalt/core/m264_blood_qwen4_stage_plan.hpp"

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

std::atomic<uint64_t> g_m264_calls{0};
thread_local basalt::core::m264::M264Status g_m264_status_tl = basalt::core::m264::M264Status::Ok;   // M281: the typed run status of the most recent dispatch on this thread
#ifdef _WIN32
typedef uint64_t (*M264Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
M264Fn g_m264 = nullptr;
bool g_m264_tried = false;
bool m264_load(std::string& err) {
    if (g_m264 != nullptr) return true;
    if (g_m264_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_m264_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_M264_QWEN4_STAGE_PLAN=1 but blood_m193.dll did not load"; return false; }
    g_m264 = (M264Fn) GetProcAddress(h, "m264_qwen4_stage_plan");
    if (g_m264 == nullptr) { err = "blood_m193.dll is missing m264_qwen4_stage_plan"; return false; }
    return true;
}
bool m264_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err, size_t expect_out = 0) {
    g_m264_status_tl = basalt::core::m264::M264Status::Ok;
    if (!m264_load(err)) { g_m264_status_tl = basalt::core::m264::M264Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc;
    try {
        rc = g_m264(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) { g_m264_status_tl = basalt::core::m264::M264Status::Exc; return false; }   // M281: a throwing dispatch is an infra failure, not a valid zero plan
    if (rc != 0) {
        err = std::string((char*) errbuf.data());
        if (err.empty()) err = "Blood Qwen4 stage plan failed";
        g_m264_status_tl = basalt::core::m264::M264Status::BloodErr;   // M281: the blood plan returned rc!=0 - NOT a valid zero plan
        return false;
    }
    if (expect_out != 0 && out.size() < expect_out) { g_m264_status_tl = basalt::core::m264::M264Status::Truncated; return false; }   // M281: the output buffer is too short for the mode's fields
    g_m264_calls.fetch_add(1, std::memory_order_relaxed);   // M278: count SUCCESSFUL Blood plans only (not failed dispatches)
    g_m264_status_tl = basalt::core::m264::M264Status::Ok;
    return true;
}
#endif
}  // namespace

namespace basalt::core::m264 {

bool blood_qwen4_stage_plan_enabled() {
    const char* e = std::getenv("BLOOD_M264_QWEN4_STAGE_PLAN");
    return e != nullptr && std::string(e) == "1";
}
uint64_t call_count() { return g_m264_calls.load(std::memory_order_relaxed); }
// M278: the dll health - the consumer gates the Blood path on enabled() && dll_ok() so a missing/corrupt
// blood_m193.dll degrades to the stock path (a live Stager) instead of the zero-plan fail-dead.
bool dll_ok() { std::string err; return m264_load(err) && g_m264 != nullptr; }
M264Status m264_last_status() { return g_m264_status_tl; }   // M281: the typed status of the most recent dispatch
bool run_raw(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err, size_t expect_out) {
    return m264_run(in, out, err, expect_out);   // M281 test seam
}
uint64_t m264_al256_ref(uint64_t v) { uint64_t t = v + 255; return t - (t % 256); }

uint64_t blood_gdn_set_bytes(uint64_t T, uint64_t C, uint64_t ZV, uint64_t HV, bool norm_rows, uint64_t gdn_work) {
#ifdef _WIN32
    std::vector<uint8_t> in(64, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, T); wr_u64(in.data(), 16, C); wr_u64(in.data(), 24, ZV); wr_u64(in.data(), 32, HV);
    wr_u64(in.data(), 40, norm_rows ? 1 : 0); wr_u64(in.data(), 48, gdn_work);
    if (!m264_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) T; (void) C; (void) ZV; (void) HV; (void) norm_rows; (void) gdn_work; return 0;
#endif
}

uint64_t blood_hc_set_bytes(uint64_t T, uint64_t LR, uint64_t D, uint64_t N, bool hc_bf16, uint64_t moe_bytes) {
#ifdef _WIN32
    std::vector<uint8_t> in(56, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, T); wr_u64(in.data(), 16, LR); wr_u64(in.data(), 24, D); wr_u64(in.data(), 32, N);
    wr_u64(in.data(), 40, hc_bf16 ? 1 : 0); wr_u64(in.data(), 48, moe_bytes);
    if (!m264_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) T; (void) LR; (void) D; (void) N; (void) hc_bf16; (void) moe_bytes; return 0;
#endif
}

uint64_t blood_qsa_set_bytes(uint64_t T, uint64_t cap, uint64_t max_blocks, uint64_t sel_batch, uint64_t attn_batch,
                             uint64_t ZV, uint64_t IDXD, uint64_t IDXQ, bool bf, uint64_t qsa_attn, uint64_t qsa_decode) {
#ifdef _WIN32
    std::vector<uint8_t> in(96, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, T); wr_u64(in.data(), 16, cap); wr_u64(in.data(), 24, max_blocks);
    wr_u64(in.data(), 32, sel_batch); wr_u64(in.data(), 40, attn_batch); wr_u64(in.data(), 48, ZV);
    wr_u64(in.data(), 56, IDXD); wr_u64(in.data(), 64, IDXQ); wr_u64(in.data(), 72, bf ? 1 : 0);
    wr_u64(in.data(), 80, qsa_attn); wr_u64(in.data(), 88, qsa_decode);
    if (!m264_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) T; (void) cap; (void) max_blocks; (void) sel_batch; (void) attn_batch; (void) ZV; (void) IDXD;
    (void) IDXQ; (void) bf; (void) qsa_attn; (void) qsa_decode; return 0;
#endif
}

uint64_t blood_moe_set_bytes(uint64_t T, uint64_t n_expert, uint64_t K, uint64_t N, uint64_t FF, uint64_t SFF,
                             bool mp_fallback, bool mp_any, bool mp_mx8_any, uint64_t mb_gu, uint64_t mb_h,
                             uint64_t mb_xq, uint64_t mb_hq, uint64_t dm_floats) {
#ifdef _WIN32
    std::vector<uint8_t> in(120, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 6);
    wr_u64(in.data(), 8, T); wr_u64(in.data(), 16, n_expert); wr_u64(in.data(), 24, K); wr_u64(in.data(), 32, N);
    wr_u64(in.data(), 40, FF); wr_u64(in.data(), 48, SFF); wr_u64(in.data(), 56, mp_fallback ? 1 : 0);
    wr_u64(in.data(), 64, mp_any ? 1 : 0); wr_u64(in.data(), 72, mp_mx8_any ? 1 : 0); wr_u64(in.data(), 80, mb_gu);
    wr_u64(in.data(), 88, mb_h); wr_u64(in.data(), 96, mb_xq); wr_u64(in.data(), 104, mb_hq);
    wr_u64(in.data(), 112, dm_floats);
    if (!m264_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) T; (void) n_expert; (void) K; (void) N; (void) FF; (void) SFF; (void) mp_fallback; (void) mp_any;
    (void) mp_mx8_any; (void) mb_gu; (void) mb_h; (void) mb_xq; (void) mb_hq; (void) dm_floats; return 0;
#endif
}

MoeBufsM blood_moe_bufs(uint64_t T, uint64_t n_expert, uint64_t K, uint64_t N, uint64_t FF, bool fused,
                        bool fp4_fused, bool fp4_every, bool fp4_pack, uint64_t mmq_q8_N, uint64_t mmq_q8_FF,
                        uint64_t fp4_x, uint64_t fp4_h, uint64_t fused_group, uint64_t fused_act,
                        int64_t stream_all_min, uint64_t gr, uint64_t fp4_a4_TK_ne, uint64_t fp4_scale_TK_ne,
                        uint64_t act_bytes_T_N) {
#ifdef _WIN32
    std::vector<uint8_t> in(168, 0), out(32, 0);
    std::string err;
    wr_u64(in.data(), 0, 7);
    wr_u64(in.data(), 8, T); wr_u64(in.data(), 16, n_expert); wr_u64(in.data(), 24, K); wr_u64(in.data(), 32, N);
    wr_u64(in.data(), 40, FF); wr_u64(in.data(), 48, fused ? 1 : 0); wr_u64(in.data(), 56, fp4_fused ? 1 : 0);
    wr_u64(in.data(), 64, fp4_every ? 1 : 0); wr_u64(in.data(), 72, fp4_pack ? 1 : 0); wr_u64(in.data(), 80, mmq_q8_N);
    wr_u64(in.data(), 88, mmq_q8_FF); wr_u64(in.data(), 96, fp4_x); wr_u64(in.data(), 104, fp4_h);
    wr_u64(in.data(), 112, fused_group); wr_u64(in.data(), 120, fused_act); wr_u64(in.data(), 128, (uint64_t) stream_all_min);
    wr_u64(in.data(), 136, gr); wr_u64(in.data(), 144, fp4_a4_TK_ne); wr_u64(in.data(), 152, fp4_scale_TK_ne);
    wr_u64(in.data(), 160, act_bytes_T_N);
    MoeBufsM b;
    if (!m264_run(in, out, err)) return b;
    b.gu = rd_u64(out.data(), 0); b.h = rd_u64(out.data(), 8); b.xq = rd_u64(out.data(), 16); b.hq = rd_u64(out.data(), 24);
    return b;
#else
    (void) T; (void) n_expert; (void) K; (void) N; (void) FF; (void) fused; (void) fp4_fused; (void) fp4_every;
    (void) fp4_pack; (void) mmq_q8_N; (void) mmq_q8_FF; (void) fp4_x; (void) fp4_h; (void) fused_group;
    (void) fused_act; (void) stream_all_min; (void) gr; (void) fp4_a4_TK_ne; (void) fp4_scale_TK_ne;
    (void) act_bytes_T_N; return {};
#endif
}

Fp4SizingM blood_fp4_sizing(uint64_t T, uint64_t N, uint64_t FF, uint64_t K, bool fp4_every, bool fp4_fused,
                            bool tma_fits, int64_t stream_all_min, uint64_t fp4_token, uint64_t fp4_a4_gr,
                            uint64_t fp4_scale_gr, uint64_t fp4_a4_TK) {
#ifdef _WIN32
    std::vector<uint8_t> in(104, 0), out(32, 0);
    std::string err;
    wr_u64(in.data(), 0, 8);
    wr_u64(in.data(), 8, T); wr_u64(in.data(), 16, N); wr_u64(in.data(), 24, FF); wr_u64(in.data(), 32, K);
    wr_u64(in.data(), 40, fp4_every ? 1 : 0); wr_u64(in.data(), 48, fp4_fused ? 1 : 0);
    wr_u64(in.data(), 56, tma_fits ? 1 : 0); wr_u64(in.data(), 64, (uint64_t) stream_all_min);
    wr_u64(in.data(), 72, fp4_token); wr_u64(in.data(), 80, fp4_a4_gr); wr_u64(in.data(), 88, fp4_scale_gr);
    wr_u64(in.data(), 96, fp4_a4_TK);
    Fp4SizingM f;
    if (!m264_run(in, out, err)) return f;
    f.fp4_x = rd_u64(out.data(), 0); f.fp4_h = rd_u64(out.data(), 8); f.gr = rd_u64(out.data(), 16); f.dm = rd_u64(out.data(), 24);
    return f;
#else
    (void) T; (void) N; (void) FF; (void) K; (void) fp4_every; (void) fp4_fused; (void) tma_fits;
    (void) stream_all_min; (void) fp4_token; (void) fp4_a4_gr; (void) fp4_scale_gr; (void) fp4_a4_TK; return {};
#endif
}

StagerPlanM blood_stager_plan(uint64_t blob_bytes, uint64_t k_ring, uint64_t gen, uint64_t n, uint64_t next,
                              uint64_t j, uint64_t cur) {
#ifdef _WIN32
    std::vector<uint8_t> in(64, 0), out(48, 0);
    std::string err;
    wr_u64(in.data(), 0, 12);
    wr_u64(in.data(), 8, blob_bytes);
    wr_u64(in.data(), 16, k_ring);
    wr_u64(in.data(), 24, gen);
    wr_u64(in.data(), 32, n);
    wr_u64(in.data(), 40, next);
    wr_u64(in.data(), 48, j);
    wr_u64(in.data(), 56, cur);
    if (!m264_run(in, out, err, 48)) return {};   // M281: expect 48 output bytes (ring_bytes/claim/buf_index/dec_gen/dec_n/dec_j)
    StagerPlanM r;
    r.ring_bytes = rd_u64(out.data(), 0);
    r.claim = rd_u64(out.data(), 8);
    r.buf_index = rd_u64(out.data(), 16);
    r.dec_gen = rd_u64(out.data(), 24);
    r.dec_n = rd_u64(out.data(), 32);
    r.dec_j = rd_u64(out.data(), 40);
    return r;
#else
    (void) blob_bytes; (void) k_ring; (void) gen; (void) n; (void) next; (void) j; (void) cur;
    return {};
#endif
}

StageM blood_take_stage(uint64_t rows, uint64_t head_dim, uint64_t kv_mode, uint64_t flags, uint64_t k8v5_key,
                        uint64_t k8v5_val, uint64_t q4_bph) {
#ifdef _WIN32
    std::vector<uint8_t> in(64, 0), out(32, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, rows); wr_u64(in.data(), 16, head_dim); wr_u64(in.data(), 24, kv_mode);
    wr_u64(in.data(), 32, flags); wr_u64(in.data(), 40, k8v5_key); wr_u64(in.data(), 48, k8v5_val);
    wr_u64(in.data(), 56, q4_bph);
    StageM s;
    if (!m264_run(in, out, err)) return s;
    s.k_bytes = rd_u64(out.data(), 0); s.v_bytes = rd_u64(out.data(), 8);
    s.k_scale = rd_u64(out.data(), 16); s.v_scale = rd_u64(out.data(), 24);
    return s;
#else
    (void) rows; (void) head_dim; (void) kv_mode; (void) flags; (void) k8v5_key; (void) k8v5_val; (void) q4_bph; return {};
#endif
}

uint64_t blood_output_bytes(uint64_t T, uint64_t N, bool tp, bool mp_any, bool mp_mx8_any, uint64_t gu_max,
                            uint64_t d_max) {
#ifdef _WIN32
    std::vector<uint8_t> in(64, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 9);
    wr_u64(in.data(), 8, T); wr_u64(in.data(), 16, N); wr_u64(in.data(), 24, tp ? 1 : 0);
    wr_u64(in.data(), 32, mp_any ? 1 : 0); wr_u64(in.data(), 40, mp_mx8_any ? 1 : 0);
    wr_u64(in.data(), 48, gu_max); wr_u64(in.data(), 56, d_max);
    if (!m264_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) T; (void) N; (void) tp; (void) mp_any; (void) mp_mx8_any; (void) gu_max; (void) d_max; return 0;
#endif
}

void blood_mmq_plan_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out) {
#ifdef _WIN32
    std::string err;
    m264_run(in, out, err);
#else
    (void) in; (void) out;
#endif
}

void blood_stq_scan_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out) {
#ifdef _WIN32
    std::string err;
    m264_run(in, out, err);
#else
    (void) in; (void) out;
#endif
}

}  // namespace basalt::core::m264