// src/core/m285_blood_mtp_draft.cpp - the M285 Qwen4 MTP draft subsystem host planning Blood ABI bridge.
// Loads blood_m193.dll once, packs each plan's flat input the pure Blood m285_mtp_draft export expects
// and hands the plan back. The stock prefill/draft_kv.cpp + decode/mtp/slots.cpp consume it under
// BLOOD_M285_MTP_DRAFT=1; a missing DLL or a Blood error leaves ok = false so the consumer keeps the
// stock planning (safe fallback). Success-only count.
#include "basalt/core/m285_blood_mtp_draft.hpp"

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

std::atomic<uint64_t> g_m285_calls{0};
#ifdef _WIN32
typedef uint64_t (*M285Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
M285Fn g_m285 = nullptr;
bool g_m285_tried = false;
bool m285_load(std::string& err) {
    if (g_m285 != nullptr) return true;
    if (g_m285_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_m285_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_M285_MTP_DRAFT=1 but blood_m193.dll did not load"; return false; }
    g_m285 = (M285Fn) GetProcAddress(h, "m285_mtp_draft");
    if (g_m285 == nullptr) { err = "blood_m193.dll is missing m285_mtp_draft"; return false; }
    return true;
}
// M289: a throwing dispatch and a too-short output buffer are infra failures too - the plan's ok stays
// false, so the consumer keeps the stock planning (the safe fallback), not a partial/garbage plan.
bool m285_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, size_t expect_out = 0) {
    std::string err;
    if (!m285_load(err)) return false;
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_m285(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        return false;   // M289: a throwing dispatch is an infra failure (ok stays false -> stock)
    }
    if (rc != 0) return false;
    if (expect_out != 0 && out.size() < expect_out) return false;   // M289: truncated output -> ok stays false -> stock
    g_m285_calls.fetch_add(1, std::memory_order_relaxed);
    return true;
}
#endif
}  // namespace

namespace basalt::core::m285 {

bool blood_mtp_draft_enabled() {
    const char* e = std::getenv("BLOOD_M285_MTP_DRAFT");
    return e != nullptr && std::string(e) == "1";
}
uint64_t call_count() { return g_m285_calls.load(std::memory_order_relaxed); }

DraftKvPlanM blood_draft_kv_plan(uint64_t n, bool g_null, bool region_null, uint64_t kv_mode, bool kv_hybrid,
                                 bool device_mismatch, uint64_t first_needed, uint64_t cell0, uint64_t Nn,
                                 uint64_t HCN, uint64_t LR, uint64_t HC, uint64_t KV, uint64_t hc,
                                 bool mmq_built, bool fits_Nn, bool fits_KV, uint64_t region_bytes,
                                 uint64_t n_slots, uint64_t page_size, uint64_t q8_bytes_hcNn) {
#ifdef _WIN32
    DraftKvPlanM r;
    std::vector<uint8_t> in(176, 0), out(64 + 64 * 8 * 2, 0);
    wr_u64(in.data(), 0, 0); wr_u64(in.data(), 8, n); wr_u64(in.data(), 16, g_null ? 1 : 0);
    wr_u64(in.data(), 24, region_null ? 1 : 0); wr_u64(in.data(), 32, kv_mode); wr_u64(in.data(), 40, kv_hybrid ? 1 : 0);
    wr_u64(in.data(), 48, device_mismatch ? 1 : 0); wr_u64(in.data(), 56, first_needed); wr_u64(in.data(), 64, cell0);
    wr_u64(in.data(), 72, Nn); wr_u64(in.data(), 80, HCN); wr_u64(in.data(), 88, LR); wr_u64(in.data(), 96, HC);
    wr_u64(in.data(), 104, KV); wr_u64(in.data(), 112, hc); wr_u64(in.data(), 120, mmq_built ? 1 : 0);
    wr_u64(in.data(), 128, fits_Nn ? 1 : 0); wr_u64(in.data(), 136, fits_KV ? 1 : 0); wr_u64(in.data(), 144, region_bytes);
    wr_u64(in.data(), 152, n_slots); wr_u64(in.data(), 160, page_size); wr_u64(in.data(), 168, q8_bytes_hcNn);
    if (!m285_run(in, out, 64 + 64 * 8 * 2)) return r;   // M289: draft_kv_plan expects 1088 out bytes
    r.ok = true;
    r.state = (int64_t) rd_u64(out.data(), 0);
    r.r0 = rd_u64(out.data(), 8);
    r.q8 = rd_u64(out.data(), 16);
    r.per_row = rd_u64(out.data(), 24);
    r.B = rd_u64(out.data(), 32);
    r.batches = rd_u64(out.data(), 40);
    r.wrote_lo = rd_u64(out.data(), 48);
    r.wrote_hi = rd_u64(out.data(), 56);
    for (uint64_t b = 0; b < r.batches && b < 64; ++b) {
        r.batch_b0[b] = rd_u64(out.data(), 64 + b * 8);
        r.batch_nb[b] = rd_u64(out.data(), 64 + 512 + b * 8);
    }
    return r;
#else
    (void) n; (void) g_null; (void) region_null; (void) kv_mode; (void) kv_hybrid; (void) device_mismatch;
    (void) first_needed; (void) cell0; (void) Nn; (void) HCN; (void) LR; (void) HC; (void) KV; (void) hc;
    (void) mmq_built; (void) fits_Nn; (void) fits_KV; (void) region_bytes; (void) n_slots; (void) page_size;
    (void) q8_bytes_hcNn; return {};
#endif
}

SlotsOkM blood_slots_ok(uint64_t n, bool dead, bool layer_path, uint64_t max_t, uint64_t seg_max_t,
                        uint64_t max_drafts, uint64_t chain_max, uint64_t pass_slots, bool pass_arena_null,
                        bool rule_on_half, const int32_t* ids, const int64_t* T, const int64_t* a,
                        const int64_t* p, const int64_t* cap, const uint64_t* in_place,
                        const uint64_t* work_holds, const uint64_t* view_ok, const int64_t* kept_end,
                        const int64_t* pend_cell0) {
#ifdef _WIN32
    SlotsOkM r;
    const uint64_t nc = n < 64 ? n : 64;
    // header 168; arrays at 168 + k*512: ids, T, a, p, cap, in_place, work_holds, view_ok, kept_end, pend_cell0.
    std::vector<uint8_t> in(168 + 10 * 512, 0), out(16 + 64 * 8, 0);
    wr_u64(in.data(), 0, 1); wr_u64(in.data(), 8, n); wr_u64(in.data(), 16, dead ? 1 : 0);
    wr_u64(in.data(), 24, layer_path ? 1 : 0); wr_u64(in.data(), 32, max_t); wr_u64(in.data(), 40, seg_max_t);
    wr_u64(in.data(), 48, max_drafts); wr_u64(in.data(), 56, chain_max); wr_u64(in.data(), 64, pass_slots);
    wr_u64(in.data(), 72, pass_arena_null ? 1 : 0); wr_u64(in.data(), 80, rule_on_half ? 1 : 0);
    const uint64_t ids_at = 168, T_at = ids_at + 512, a_at = T_at + 512, p_at = a_at + 512, cap_at = p_at + 512,
                   in_place_at = cap_at + 512, work_holds_at = in_place_at + 512, view_ok_at = work_holds_at + 512,
                   kept_end_at = view_ok_at + 512, pend_cell0_at = kept_end_at + 512;
    for (uint64_t i = 0; i < nc; ++i) {
        wr_u64(in.data(), ids_at + i * 8, (uint64_t) ids[i]);
        wr_u64(in.data(), T_at + i * 8, (uint64_t) T[i]);
        wr_u64(in.data(), a_at + i * 8, (uint64_t) a[i]);
        wr_u64(in.data(), p_at + i * 8, (uint64_t) p[i]);
        wr_u64(in.data(), cap_at + i * 8, (uint64_t) cap[i]);
        wr_u64(in.data(), in_place_at + i * 8, in_place[i]);
        wr_u64(in.data(), work_holds_at + i * 8, work_holds[i]);
        wr_u64(in.data(), view_ok_at + i * 8, view_ok[i]);
        wr_u64(in.data(), kept_end_at + i * 8, (uint64_t) kept_end[i]);
        wr_u64(in.data(), pend_cell0_at + i * 8, (uint64_t) pend_cell0[i]);
    }
    if (!m285_run(in, out, 16 + 64 * 8)) return r;   // M289: slots_ok expects 528 out bytes
    r.ok = true;
    r.ok_flag = rd_u64(out.data(), 0);
    r.bucket = rd_u64(out.data(), 8);
    for (uint64_t i = 0; i < nc; ++i) r.lo[i] = rd_u64(out.data(), 16 + i * 8);
    return r;
#else
    (void) n; (void) dead; (void) layer_path; (void) max_t; (void) seg_max_t; (void) max_drafts; (void) chain_max;
    (void) pass_slots; (void) pass_arena_null; (void) rule_on_half; (void) ids; (void) T; (void) a; (void) p;
    (void) cap; (void) in_place; (void) work_holds; (void) view_ok; (void) kept_end; (void) pend_cell0; return {};
#endif
}

ChainsPlanM blood_chains_plan(uint64_t n, uint64_t max_t, uint64_t max_drafts, uint64_t chain_max,
                              bool rule_on_half, const int64_t* cap) {
#ifdef _WIN32
    ChainsPlanM r;
    const uint64_t nc = n < 64 ? n : 64;
    // header 48 (mode/n/max_t/max_drafts/chain_max/rule_on_half); cap array at 48.
    std::vector<uint8_t> in(48 + 64 * 8, 0), out(16 + 64 * 8, 0);
    wr_u64(in.data(), 0, 2); wr_u64(in.data(), 8, n); wr_u64(in.data(), 16, max_t); wr_u64(in.data(), 24, max_drafts);
    wr_u64(in.data(), 32, chain_max); wr_u64(in.data(), 40, rule_on_half ? 1 : 0);
    for (uint64_t i = 0; i < nc; ++i) wr_u64(in.data(), 48 + i * 8, (uint64_t) cap[i]);
    if (!m285_run(in, out, 16 + 64 * 8)) return r;   // M289: chains_plan expects 528 out bytes
    r.ok = true;
    r.chains_ok = rd_u64(out.data(), 0);
    r.max_steps = rd_u64(out.data(), 8);
    for (uint64_t i = 0; i < nc; ++i) r.cap_of[i] = rd_u64(out.data(), 16 + i * 8);
    return r;
#else
    (void) n; (void) max_t; (void) max_drafts; (void) chain_max; (void) rule_on_half; (void) cap; return {};
#endif
}

RoundStateM blood_round_state(uint64_t view, uint64_t cur, uint64_t dirty_lo, uint64_t dirty_hi,
                              uint64_t store_hi, uint64_t store_lo, uint64_t pend_tok, uint64_t pend_cell0,
                              uint64_t n_xused, uint64_t tier, uint64_t tier2_recent, uint64_t rounds,
                              uint64_t r_view, uint64_t r_cur, uint64_t r_dirty_lo, uint64_t r_dirty_hi,
                              uint64_t r_store_hi, uint64_t r_store_lo, uint64_t r_pend_tok,
                              uint64_t r_pend_cell0, uint64_t r_n_xused, uint64_t r_tier,
                              uint64_t r_tier2_recent, uint64_t r_rounds) {
#ifdef _WIN32
    RoundStateM r;
    std::vector<uint8_t> in(224, 0), out(56, 0);
    wr_u64(in.data(), 0, 3); wr_u64(in.data(), 8, view); wr_u64(in.data(), 16, cur); wr_u64(in.data(), 24, dirty_lo);
    wr_u64(in.data(), 32, dirty_hi); wr_u64(in.data(), 40, store_hi); wr_u64(in.data(), 48, store_lo);
    wr_u64(in.data(), 56, pend_tok); wr_u64(in.data(), 64, pend_cell0); wr_u64(in.data(), 88, n_xused);
    wr_u64(in.data(), 96, tier); wr_u64(in.data(), 104, tier2_recent); wr_u64(in.data(), 112, rounds);
    wr_u64(in.data(), 120, r_view); wr_u64(in.data(), 128, r_cur); wr_u64(in.data(), 136, r_dirty_lo);
    wr_u64(in.data(), 144, r_dirty_hi); wr_u64(in.data(), 152, r_store_hi); wr_u64(in.data(), 160, r_store_lo);
    wr_u64(in.data(), 168, r_pend_tok); wr_u64(in.data(), 176, r_pend_cell0); wr_u64(in.data(), 184, r_n_xused);
    wr_u64(in.data(), 192, r_tier); wr_u64(in.data(), 200, r_tier2_recent); wr_u64(in.data(), 208, r_rounds);
    if (!m285_run(in, out, 56)) return r;   // M289: round_state expects 56 out bytes
    r.ok = true;
    r.same = rd_u64(out.data(), 0);
    r.memset_needed = rd_u64(out.data(), 8);
    r.page_table_view = rd_u64(out.data(), 16);
    r.new_view = rd_u64(out.data(), 24);
    r.new_cur = rd_u64(out.data(), 32);
    r.new_n_xused = rd_u64(out.data(), 40);
    r.new_tier = rd_u64(out.data(), 48);
    return r;
#else
    (void) view; (void) cur; (void) dirty_lo; (void) dirty_hi; (void) store_hi; (void) store_lo; (void) pend_tok;
    (void) pend_cell0; (void) n_xused; (void) tier; (void) tier2_recent; (void) rounds; (void) r_view; (void) r_cur;
    (void) r_dirty_lo; (void) r_dirty_hi; (void) r_store_hi; (void) r_store_lo; (void) r_pend_tok;
    (void) r_pend_cell0; (void) r_n_xused; (void) r_tier; (void) r_tier2_recent; (void) r_rounds; return {};
#endif
}

}  // namespace basalt::core::m285