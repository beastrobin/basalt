// src/core/mf28_deepseek41_prefill_scheduling.cpp - the MF28 DeepSeek v4 prefill host scheduling Blood ABI bridge.
// Loads blood_m193.dll once, packs each mode's flat input the pure Blood mf28_deepseek41_prefill_scheduling export
// expects and hands the decision back. The stock deepseek41 prefill_plan.hpp engram_stripe + prefill.cpp run's cut
// scheduling / init's stage_raw_bytes + prefill_ffn.cpp iq_layer / max_rows / all_vram_iq gate consume it under
// BLOOD_MF28_DEEPSEEK41_PREFILL_SCHEDULING=1; a missing DLL or a Blood error falls back to stock (safe).
#include "basalt/core/mf28_deepseek41_prefill_scheduling.hpp"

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

std::atomic<uint64_t> g_mf28_calls{0};
thread_local basalt::core::mf28::Mf28Status g_mf28_status = basalt::core::mf28::Mf28Status::Ok;

#ifdef _WIN32
typedef uint64_t (*Mf28Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
Mf28Fn g_mf28 = nullptr;
bool g_mf28_tried = false;
bool mf28_load(std::string& err) {
    if (g_mf28 != nullptr) return true;
    if (g_mf28_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_mf28_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_MF28_DEEPSEEK41_PREFILL_SCHEDULING=1 but blood_m193.dll did not load"; return false; }
    g_mf28 = (Mf28Fn) GetProcAddress(h, "mf28_deepseek41_prefill_scheduling");
    if (g_mf28 == nullptr) { err = "blood_m193.dll is missing mf28_deepseek41_prefill_scheduling"; return false; }
    return true;
}
bool mf28_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    using basalt::core::mf28::Mf28Status;
    if (!mf28_load(err)) { g_mf28_status = Mf28Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_mf28(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_mf28_status = Mf28Status::Exc; err = "Blood mf28 dispatch threw"; return false;
    }
    if (rc == 0) {
        g_mf28_status = Mf28Status::Ok;
        g_mf28_calls.fetch_add(1, std::memory_order_relaxed);   // count only success (Ok).
        return true;
    }
    err.assign((char*) errbuf.data());
    if (rc == 2) {   // typed unsupported: stock fallback, NOT counted as success.
        if (err.empty()) err = "Blood mf28 typed unsupported";
        g_mf28_status = Mf28Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood mf28 plan failed";
    g_mf28_status = Mf28Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::mf28 {

bool blood_mf28_enabled() {
    const char* e = std::getenv("BLOOD_MF28_DEEPSEEK41_PREFILL_SCHEDULING");
    return e != nullptr && std::string(e) == "1";
}
Mf28Status last_status() { return g_mf28_status; }
uint64_t call_count() { return g_mf28_calls.load(std::memory_order_relaxed); }

uint64_t blood_engram_stripe(uint64_t cap) {
#ifdef _WIN32
    std::vector<uint8_t> in(16, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, cap);
    if (!mf28_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) cap; return 0;
#endif
}

PrefillCutCheck blood_prefill_cut(int64_t pos0, int64_t n, int64_t rows_after, int64_t n_layers, int64_t yl,
                                  int64_t window) {
#ifdef _WIN32
    std::vector<uint8_t> in(56, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, (uint64_t) pos0);
    wr_u64(in.data(), 16, (uint64_t) n);
    wr_u64(in.data(), 24, (uint64_t) rows_after);
    wr_u64(in.data(), 32, (uint64_t) n_layers);
    wr_u64(in.data(), 40, (uint64_t) yl);
    wr_u64(in.data(), 48, (uint64_t) window);
    PrefillCutCheck r{0, 0};
    if (!mf28_run(in, out, err)) return r;
    r.cut = rd_u64(out.data(), 0);
    r.left_rows = rd_u64(out.data(), 8);
    return r;
#else
    (void) pos0; (void) n; (void) rows_after; (void) n_layers; (void) yl; (void) window; return {0, 0};
#endif
}

uint64_t blood_prefill_ffn_iq_layer(bool has_iq, bool iq_allowed, bool iq_supported) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, has_iq ? 1 : 0);
    wr_u64(in.data(), 16, iq_allowed ? 1 : 0);
    wr_u64(in.data(), 24, iq_supported ? 1 : 0);
    if (!mf28_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) has_iq; (void) iq_allowed; (void) iq_supported; return 0;
#endif
}

uint64_t blood_prefill_stage_rows(uint64_t n_used, uint64_t chunk, uint64_t experts) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, n_used);
    wr_u64(in.data(), 16, chunk);
    wr_u64(in.data(), 24, experts);
    if (!mf28_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) n_used; (void) chunk; (void) experts; return 0;
#endif
}

uint64_t blood_prefill_stage_raw_bytes(uint64_t cap, uint64_t n_cols, uint64_t row_bytes) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, cap);
    wr_u64(in.data(), 16, n_cols);
    wr_u64(in.data(), 24, row_bytes);
    if (!mf28_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) cap; (void) n_cols; (void) row_bytes; return 0;
#endif
}

uint64_t blood_prefill_ffn_all_vram_iq_gate(bool has_iq, bool has_tier, bool has_share, uint64_t il, uint64_t tier_lo) {
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, has_iq ? 1 : 0);
    wr_u64(in.data(), 16, has_tier ? 1 : 0);
    wr_u64(in.data(), 24, has_share ? 1 : 0);
    wr_u64(in.data(), 32, il);
    wr_u64(in.data(), 40, tier_lo);
    if (!mf28_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) has_iq; (void) has_tier; (void) has_share; (void) il; (void) tier_lo; return 0;
#endif
}

}  // namespace basalt::core::mf28
