// src/core/mf7_hy4flash_session.cpp - the MF7 Hy4-flash session state machine / KV pool planning Blood ABI
// bridge. Loads blood_m193.dll once, packs each decision's flat input the pure Blood mf7_hy4flash_session export
// expects and hands the decision back. The stock hy4flash session_state.cpp (kv_fits_after, kv_trim, running_state,
// cells_bytes, save_cells, can_copy_cells_from) consumes it under BLOOD_MF7_HY4FLASH_SESSION=1; a missing DLL or a
// Blood error falls back to stock (safe).
#include "basalt/core/mf7_hy4flash_session.hpp"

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

std::atomic<uint64_t> g_mf7_calls{0};
thread_local basalt::core::mf7::Mf7Status g_mf7_status = basalt::core::mf7::Mf7Status::Ok;

#ifdef _WIN32
typedef uint64_t (*Mf7Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
Mf7Fn g_mf7 = nullptr;
bool g_mf7_tried = false;
bool mf7_load(std::string& err) {
    if (g_mf7 != nullptr) return true;
    if (g_mf7_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_mf7_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_MF7_HY4FLASH_SESSION=1 but blood_m193.dll did not load"; return false; }
    g_mf7 = (Mf7Fn) GetProcAddress(h, "mf7_hy4flash_session");
    if (g_mf7 == nullptr) { err = "blood_m193.dll is missing mf7_hy4flash_session"; return false; }
    return true;
}
bool mf7_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    using basalt::core::mf7::Mf7Status;
    if (!mf7_load(err)) { g_mf7_status = Mf7Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_mf7(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_mf7_status = Mf7Status::Exc; err = "Blood mf7 dispatch threw"; return false;
    }
    if (rc == 0) {
        g_mf7_status = Mf7Status::Ok;
        g_mf7_calls.fetch_add(1, std::memory_order_relaxed);   // count only success (Ok).
        return true;
    }
    err.assign((char*) errbuf.data());
    if (rc == 2) {   // typed unsupported: stock fallback, NOT counted as success.
        if (err.empty()) err = "Blood mf7 typed unsupported";
        g_mf7_status = Mf7Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood mf7 plan failed";
    g_mf7_status = Mf7Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::mf7 {

bool blood_mf7_enabled() {
    const char* e = std::getenv("BLOOD_MF7_HY4FLASH_SESSION");
    return e != nullptr && std::string(e) == "1";
}
Mf7Status last_status() { return g_mf7_status; }
uint64_t call_count() { return g_mf7_calls.load(std::memory_order_relaxed); }

uint64_t blood_kv_fits_grow(int64_t positions, int64_t backed, bool dfly, bool is_head_card, uint64_t unmapped,
                            uint64_t drafter_bytes, uint64_t growth) {
#ifdef _WIN32
    std::vector<uint8_t> in(64, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, (uint64_t) positions);
    wr_u64(in.data(), 16, (uint64_t) backed);
    wr_u64(in.data(), 24, dfly ? 1 : 0);
    wr_u64(in.data(), 32, is_head_card ? 1 : 0);
    wr_u64(in.data(), 40, unmapped);
    wr_u64(in.data(), 48, drafter_bytes);
    wr_u64(in.data(), 56, growth);
    if (!mf7_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) positions; (void) backed; (void) dfly; (void) is_head_card; (void) unmapped; (void) drafter_bytes; (void) growth; return 0;
#endif
}

KvTrimState blood_kv_trim_state(int64_t positions, int64_t backed, int64_t cells_valid) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, (uint64_t) positions);
    wr_u64(in.data(), 16, (uint64_t) backed);
    wr_u64(in.data(), 24, (uint64_t) cells_valid);
    KvTrimState s;
    if (!mf7_run(in, out, err)) return s;
    s.backed = (int64_t) rd_u64(out.data(), 0);
    s.cells_valid = (int64_t) rd_u64(out.data(), 8);
    return s;
#else
    (void) positions; (void) backed; (void) cells_valid; return {};
#endif
}

int blood_running_checkpoint_validate(int64_t pos, int64_t context, int64_t hist_size, int k_swa_step, int64_t cells_valid,
                                      bool save, bool active_state) {
#ifdef _WIN32
    std::vector<uint8_t> in(64, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, (uint64_t) pos);
    wr_u64(in.data(), 16, (uint64_t) context);
    wr_u64(in.data(), 24, (uint64_t) hist_size);
    wr_u64(in.data(), 32, (uint64_t) k_swa_step);
    wr_u64(in.data(), 40, (uint64_t) cells_valid);
    wr_u64(in.data(), 48, save ? 1 : 0);
    wr_u64(in.data(), 56, active_state ? 1 : 0);
    if (!mf7_run(in, out, err)) return -1;
    return (int) (int64_t) rd_u64(out.data(), 0);
#else
    (void) pos; (void) context; (void) hist_size; (void) k_swa_step; (void) cells_valid; (void) save; (void) active_state; return -1;
#endif
}

uint64_t blood_cells_bytes(int64_t positions, int64_t sparse_layers, uint64_t kv_row_bytes, uint64_t k_pool_size,
                           uint64_t k_pool_row_bytes) {
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, (uint64_t) positions);
    wr_u64(in.data(), 16, (uint64_t) sparse_layers);
    wr_u64(in.data(), 24, kv_row_bytes);
    wr_u64(in.data(), 32, k_pool_size);
    wr_u64(in.data(), 40, k_pool_row_bytes);
    if (!mf7_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) positions; (void) sparse_layers; (void) kv_row_bytes; (void) k_pool_size; (void) k_pool_row_bytes; return 0;
#endif
}

SaveCellsSizing blood_save_cells_sizing(int64_t positions, uint64_t sparse_row_bytes, uint64_t idx_pool, uint64_t idx_dim,
                                        uint64_t pool_backed) {
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(32, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, (uint64_t) positions);
    wr_u64(in.data(), 16, sparse_row_bytes);
    wr_u64(in.data(), 24, idx_pool);
    wr_u64(in.data(), 32, idx_dim);
    wr_u64(in.data(), 40, pool_backed);
    SaveCellsSizing s;
    if (!mf7_run(in, out, err)) return s;
    s.pools = rd_u64(out.data(), 0);
    s.k_bytes = rd_u64(out.data(), 8);
    s.p_bytes = rd_u64(out.data(), 16);
    s.pooled_backed = rd_u64(out.data(), 24);
    return s;
#else
    (void) positions; (void) sparse_row_bytes; (void) idx_pool; (void) idx_dim; (void) pool_backed; return {};
#endif
}

bool blood_can_copy_cells(int64_t positions, int64_t context, int64_t backed, int64_t cells_valid, bool split_match,
                          bool cut_match) {
#ifdef _WIN32
    std::vector<uint8_t> in(56, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, (uint64_t) positions);
    wr_u64(in.data(), 16, (uint64_t) context);
    wr_u64(in.data(), 24, (uint64_t) backed);
    wr_u64(in.data(), 32, (uint64_t) cells_valid);
    wr_u64(in.data(), 40, split_match ? 1 : 0);
    wr_u64(in.data(), 48, cut_match ? 1 : 0);
    if (!mf7_run(in, out, err)) return false;
    return rd_u64(out.data(), 0) != 0;
#else
    (void) positions; (void) context; (void) backed; (void) cells_valid; (void) split_match; (void) cut_match; return false;
#endif
}

}  // namespace basalt::core::mf7
