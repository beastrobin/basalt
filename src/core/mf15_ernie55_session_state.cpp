// src/core/mf15_ernie55_session_state.cpp - the MF15 ERNIE-5.5-Flash actual session state / continuation / checkpoint /
// KV restore Blood ABI bridge. Loads blood_m193.dll once, packs each decision's flat input the pure Blood
// mf15_ernie55_session_state export expects and hands the decision back. The stock ernie55 session_state.cpp
// (running_bytes / running_restored / cells_bytes / can_copy_cells_from / save_cells / trim_kv) consumes it under
// BLOOD_MF15_ERNIE55_SESSION_STATE=1; a missing DLL or a Blood error falls back to stock (safe).
#include "basalt/core/mf15_ernie55_session_state.hpp"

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

std::atomic<uint64_t> g_mf15_calls{0};
thread_local basalt::core::mf15::Mf15Status g_mf15_status = basalt::core::mf15::Mf15Status::Ok;

#ifdef _WIN32
typedef uint64_t (*Mf15Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
Mf15Fn g_mf15 = nullptr;
bool g_mf15_tried = false;
bool mf15_load(std::string& err) {
    if (g_mf15 != nullptr) return true;
    if (g_mf15_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_mf15_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_MF15_ERNIE55_SESSION_STATE=1 but blood_m193.dll did not load"; return false; }
    g_mf15 = (Mf15Fn) GetProcAddress(h, "mf15_ernie55_session_state");
    if (g_mf15 == nullptr) { err = "blood_m193.dll is missing mf15_ernie55_session_state"; return false; }
    return true;
}
bool mf15_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    using basalt::core::mf15::Mf15Status;
    if (!mf15_load(err)) { g_mf15_status = Mf15Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_mf15(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_mf15_status = Mf15Status::Exc; err = "Blood mf15 dispatch threw"; return false;
    }
    if (rc == 0) {
        g_mf15_status = Mf15Status::Ok;
        g_mf15_calls.fetch_add(1, std::memory_order_relaxed);   // count only success (Ok).
        return true;
    }
    err.assign((char*) errbuf.data());
    if (rc == 2) {   // typed unsupported: stock fallback, NOT counted as success.
        if (err.empty()) err = "Blood mf15 typed unsupported";
        g_mf15_status = Mf15Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood mf15 plan failed";
    g_mf15_status = Mf15Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::mf15 {

bool blood_mf15_enabled() {
    const char* e = std::getenv("BLOOD_MF15_ERNIE55_SESSION_STATE");
    return e != nullptr && std::string(e) == "1";
}
Mf15Status last_status() { return g_mf15_status; }
uint64_t call_count() { return g_mf15_calls.load(std::memory_order_relaxed); }

uint64_t blood_running_bytes(uint64_t win_bytes, uint64_t state_bytes, uint64_t n_hca) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, win_bytes);
    wr_u64(in.data(), 16, state_bytes);
    wr_u64(in.data(), 24, n_hca);
    if (!mf15_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) win_bytes; (void) state_bytes; (void) n_hca; return 0;
#endif
}

RunningRestoredCheck blood_running_restored_validate(int64_t pos, int64_t cells_valid) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(24, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, (uint64_t) pos);
    wr_u64(in.data(), 16, (uint64_t) cells_valid);
    RunningRestoredCheck r{false, 0, 0};
    if (!mf15_run(in, out, err)) return r;
    r.ok = rd_u64(out.data(), 0) != 0;
    r.error_code = (int) rd_u64(out.data(), 8);
    r.cells_valid_out = (int64_t) rd_u64(out.data(), 16);
    return r;
#else
    (void) pos; (void) cells_valid; return {false, 0, 0};
#endif
}

uint64_t blood_cells_bytes(int64_t positions, uint64_t hca_r, uint64_t dsa_r, uint64_t idx_r, uint64_t n_dsa,
                           uint64_t n_hca, uint64_t ratio) {
#ifdef _WIN32
    std::vector<uint8_t> in(64, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, (uint64_t) positions);
    wr_u64(in.data(), 16, hca_r);
    wr_u64(in.data(), 24, dsa_r);
    wr_u64(in.data(), 32, idx_r);
    wr_u64(in.data(), 40, n_dsa);
    wr_u64(in.data(), 48, n_hca);
    wr_u64(in.data(), 56, ratio);
    if (!mf15_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) positions; (void) hca_r; (void) dsa_r; (void) idx_r; (void) n_dsa; (void) n_hca; (void) ratio; return 0;
#endif
}

CanCopyCellsCheck blood_can_copy_cells_from(int64_t positions, int64_t context, int64_t cells_valid, int64_t backed,
                                            bool nc_match, bool split_match, bool cut_match, bool hca_size_match,
                                            bool dsa_size_match) {
#ifdef _WIN32
    std::vector<uint8_t> in(80, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, (uint64_t) positions);
    wr_u64(in.data(), 16, (uint64_t) context);
    wr_u64(in.data(), 24, (uint64_t) cells_valid);
    wr_u64(in.data(), 32, (uint64_t) backed);
    wr_u64(in.data(), 40, nc_match ? 1 : 0);
    wr_u64(in.data(), 48, split_match ? 1 : 0);
    wr_u64(in.data(), 56, cut_match ? 1 : 0);
    wr_u64(in.data(), 64, hca_size_match ? 1 : 0);
    wr_u64(in.data(), 72, dsa_size_match ? 1 : 0);
    CanCopyCellsCheck r{false, 0};
    if (!mf15_run(in, out, err)) return r;
    r.ok = rd_u64(out.data(), 0) != 0;
    r.error_code = (int) rd_u64(out.data(), 8);
    return r;
#else
    (void) positions; (void) context; (void) cells_valid; (void) backed; (void) nc_match; (void) split_match; (void) cut_match; (void) hca_size_match; (void) dsa_size_match;
    return {false, 0};
#endif
}

SaveCellsCheck blood_save_cells_positions(int64_t positions, int64_t context, uint64_t dsa_r, uint64_t idx_r,
                                          uint64_t hca_r, uint64_t ratio, uint64_t n_dsa, uint64_t n_hca) {
#ifdef _WIN32
    std::vector<uint8_t> in(72, 0), out(40, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, (uint64_t) positions);
    wr_u64(in.data(), 16, (uint64_t) context);
    wr_u64(in.data(), 24, dsa_r);
    wr_u64(in.data(), 32, idx_r);
    wr_u64(in.data(), 40, hca_r);
    wr_u64(in.data(), 48, ratio);
    wr_u64(in.data(), 56, n_dsa);
    wr_u64(in.data(), 64, n_hca);
    SaveCellsCheck r{false, 0, 0, 0, 0};
    if (!mf15_run(in, out, err)) return r;
    r.ok = rd_u64(out.data(), 0) != 0;
    r.error_code = (int) rd_u64(out.data(), 8);
    r.dsa_k_bytes = rd_u64(out.data(), 16);
    r.dsa_v_bytes = rd_u64(out.data(), 24);
    r.hca_pooled_bytes = rd_u64(out.data(), 32);
    return r;
#else
    (void) positions; (void) context; (void) dsa_r; (void) idx_r; (void) hca_r; (void) ratio; (void) n_dsa; (void) n_hca;
    return {false, 0, 0, 0, 0};
#endif
}

TrimKvCheck blood_trim_kv(int64_t keep, int64_t kv_base, int64_t context, int64_t backed, int64_t kGrowPositions,
                          bool elastic) {
#ifdef _WIN32
    std::vector<uint8_t> in(56, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, (uint64_t) keep);
    wr_u64(in.data(), 16, (uint64_t) kv_base);
    wr_u64(in.data(), 24, (uint64_t) context);
    wr_u64(in.data(), 32, (uint64_t) backed);
    wr_u64(in.data(), 40, (uint64_t) kGrowPositions);
    wr_u64(in.data(), 48, elastic ? 1 : 0);
    TrimKvCheck r{0, 0};
    if (!mf15_run(in, out, err)) return r;
    r.freed = (int64_t) rd_u64(out.data(), 0);
    r.target = (int64_t) rd_u64(out.data(), 8);
    return r;
#else
    (void) keep; (void) kv_base; (void) context; (void) backed; (void) kGrowPositions; (void) elastic;
    return {0, 0};
#endif
}

}  // namespace basalt::core::mf15
