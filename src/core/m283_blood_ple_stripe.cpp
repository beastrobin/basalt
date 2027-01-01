// src/core/m283_blood_ple_stripe.cpp - the M283 Qwen4exp PLE/engram stripe host planning Blood ABI bridge.
// Loads blood_m193.dll once, packs each plan's flat input the pure Blood m283_ple_stripe export expects
// and hands the plan back. The stock prefill/ple.cpp consumes it under BLOOD_M283_PLE_STRIPE=1; a missing
// DLL or a Blood error leaves ok = false so the consumer keeps the stock planning (safe fallback).
#include "basalt/core/m283_blood_ple_stripe.hpp"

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

std::atomic<uint64_t> g_m283_calls{0};
#ifdef _WIN32
typedef uint64_t (*M283Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
M283Fn g_m283 = nullptr;
bool g_m283_tried = false;
bool m283_load(std::string& err) {
    if (g_m283 != nullptr) return true;
    if (g_m283_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_m283_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_M283_PLE_STRIPE=1 but blood_m193.dll did not load"; return false; }
    g_m283 = (M283Fn) GetProcAddress(h, "m283_ple_stripe");
    if (g_m283 == nullptr) { err = "blood_m193.dll is missing m283_ple_stripe"; return false; }
    return true;
}
// success-only count: the counter advances only when Blood returned a plan (rc == 0). M286: a throwing
// dispatch and a too-short output buffer are infra failures too - the plan's ok stays false, so the
// consumer keeps the stock planning (the safe fallback), not a partial/garbage plan read as valid.
bool m283_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, size_t expect_out = 0) {
    std::string err;
    if (!m283_load(err)) return false;
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_m283(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        return false;   // M286: a throwing dispatch is an infra failure (ok stays false -> stock)
    }
    if (rc != 0) return false;
    if (expect_out != 0 && out.size() < expect_out) return false;   // M286: truncated output -> ok stays false -> stock
    g_m283_calls.fetch_add(1, std::memory_order_relaxed);
    return true;
}
#endif
}  // namespace

namespace basalt::core::m283 {

bool blood_ple_stripe_enabled() {
    const char* e = std::getenv("BLOOD_M283_PLE_STRIPE");
    return e != nullptr && std::string(e) == "1";
}
uint64_t call_count() { return g_m283_calls.load(std::memory_order_relaxed); }

GatherPlanM blood_gather_plan(uint64_t T, bool is_mmap, bool locked, bool ram_staged, uint64_t k_per_thread) {
#ifdef _WIN32
    GatherPlanM r;
    std::vector<uint8_t> in(48, 0), out(88, 0);
    wr_u64(in.data(), 0, 0); wr_u64(in.data(), 8, T); wr_u64(in.data(), 16, is_mmap ? 1 : 0);
    wr_u64(in.data(), 24, locked ? 1 : 0); wr_u64(in.data(), 32, ram_staged ? 1 : 0);
    wr_u64(in.data(), 40, k_per_thread);
    if (!m283_run(in, out, 88)) return r;   // M286: gather_plan expects 88 out bytes
    r.ok = true;
    r.nt = rd_u64(out.data(), 0);
    r.split = rd_u64(out.data(), 8);
    for (uint64_t w = 0; w <= 8; ++w) r.bound[w] = rd_u64(out.data(), 16 + w * 8);
    return r;
#else
    (void) T; (void) is_mmap; (void) locked; (void) ram_staged; (void) k_per_thread; return {};
#endif
}

LandPlanM blood_land_plan(bool ple_pending, bool ple_next_ok, bool side_in, bool ple_go_null,
                          bool ple_pageable_empty, uint64_t c0, uint64_t T, uint64_t n, uint64_t buf,
                          bool warm_pending, bool warm_pos0_eq, uint64_t warm_tok_len, uint64_t k_slice) {
#ifdef _WIN32
    LandPlanM r;
    std::vector<uint8_t> in(112, 0), out(56 + 64 * 16, 0);
    wr_u64(in.data(), 0, 1); wr_u64(in.data(), 8, ple_pending ? 1 : 0); wr_u64(in.data(), 16, ple_next_ok ? 1 : 0);
    wr_u64(in.data(), 24, side_in ? 1 : 0); wr_u64(in.data(), 32, ple_go_null ? 1 : 0);
    wr_u64(in.data(), 40, ple_pageable_empty ? 1 : 0); wr_u64(in.data(), 48, c0); wr_u64(in.data(), 56, T);
    wr_u64(in.data(), 64, n); wr_u64(in.data(), 72, buf); wr_u64(in.data(), 80, warm_pending ? 1 : 0);
    wr_u64(in.data(), 88, warm_pos0_eq ? 1 : 0); wr_u64(in.data(), 96, warm_tok_len); wr_u64(in.data(), 104, k_slice);
    if (!m283_run(in, out, 56 + 64 * 16)) return r;   // M286: land_plan expects 1080 out bytes
    r.ok = true;
    r.state = (int64_t) rd_u64(out.data(), 0);
    r.side = rd_u64(out.data(), 8);
    r.next_gather = rd_u64(out.data(), 16);
    r.gather_buf = rd_u64(out.data(), 24);
    r.buf_new = rd_u64(out.data(), 32);
    r.warm_restart = rd_u64(out.data(), 40);
    r.warm_slices = rd_u64(out.data(), 48);
    for (uint64_t w = 0; w < r.warm_slices && w < 64; ++w) {
        r.slice_a[w] = rd_u64(out.data(), 56 + w * 16);
        r.slice_b[w] = rd_u64(out.data(), 56 + w * 16 + 8);
    }
    return r;
#else
    (void) ple_pending; (void) ple_next_ok; (void) side_in; (void) ple_go_null; (void) ple_pageable_empty;
    (void) c0; (void) T; (void) n; (void) buf; (void) warm_pending; (void) warm_pos0_eq; (void) warm_tok_len;
    (void) k_slice; return {};
#endif
}

RowsPlanM blood_rows_plan(uint64_t T, uint64_t region_bytes, uint64_t HD, uint64_t N) {
#ifdef _WIN32
    RowsPlanM r;
    std::vector<uint8_t> in(40, 0), out(24 + 64 * 8 * 2, 0);
    wr_u64(in.data(), 0, 2); wr_u64(in.data(), 8, T); wr_u64(in.data(), 16, region_bytes);
    wr_u64(in.data(), 24, HD); wr_u64(in.data(), 32, N);
    if (!m283_run(in, out, 24 + 64 * 8 * 2)) return r;   // M286: rows_plan expects 1048 out bytes
    r.ok = true;
    r.per_token = rd_u64(out.data(), 0);
    r.SB = rd_u64(out.data(), 8);
    r.subs = rd_u64(out.data(), 16);
    for (uint64_t w = 0; w < r.subs && w < 64; ++w) {
        r.sub_start[w] = rd_u64(out.data(), 24 + w * 8);
        r.sub_nb[w] = rd_u64(out.data(), 24 + 64 * 8 + w * 8);
    }
    return r;
#else
    (void) T; (void) region_bytes; (void) HD; (void) N; return {};
#endif
}

}  // namespace basalt::core::m283