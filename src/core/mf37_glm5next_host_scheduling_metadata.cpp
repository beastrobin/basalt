// src/core/mf37_glm5next_host_scheduling_metadata.cpp - the MF37 GLM5Next session host scheduling / metadata lifecycle Blood
// ABI bridge. Loads blood_m193.dll once, packs each mode's flat input the pure Blood mf37_glm5next_host_scheduling_metadata
// export expects and hands the decision back. The stock glm5next session.cpp (mla_scratch_units, fixed_units, fit_window,
// window_cost, window_cap, check_fits, pooled_rows_for, disk_row_cells) consumes it under
// BLOOD_MF37_GLM5NEXT_HOST_SCHEDULING_METADATA=1; a missing DLL or a Blood error falls back to stock (safe).
#include "basalt/core/mf37_glm5next_host_scheduling_metadata.hpp"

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

std::atomic<uint64_t> g_mf37_calls{0};
thread_local basalt::core::mf37::Mf37Status g_mf37_status = basalt::core::mf37::Mf37Status::Ok;

#ifdef _WIN32
typedef uint64_t (*Mf37Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
Mf37Fn g_mf37 = nullptr;
bool g_mf37_tried = false;
bool mf37_load(std::string& err) {
    if (g_mf37 != nullptr) return true;
    if (g_mf37_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_mf37_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_MF37_GLM5NEXT_HOST_SCHEDULING_METADATA=1 but blood_m193.dll did not load"; return false; }
    g_mf37 = (Mf37Fn) GetProcAddress(h, "mf37_glm5next_host_scheduling_metadata");
    if (g_mf37 == nullptr) { err = "blood_m193.dll is missing mf37_glm5next_host_scheduling_metadata"; return false; }
    return true;
}
bool mf37_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    using basalt::core::mf37::Mf37Status;
    if (!mf37_load(err)) { g_mf37_status = Mf37Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_mf37(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_mf37_status = Mf37Status::Exc; err = "Blood mf37 dispatch threw"; return false;
    }
    if (rc == 0) {
        g_mf37_status = Mf37Status::Ok;
        g_mf37_calls.fetch_add(1, std::memory_order_relaxed);   // count only success (Ok).
        return true;
    }
    err.assign((char*) errbuf.data());
    if (rc == 2) {   // typed unsupported: stock fallback, NOT counted as success.
        if (err.empty()) err = "Blood mf37 typed unsupported";
        g_mf37_status = Mf37Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood mf37 plan failed";
    g_mf37_status = Mf37Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::mf37 {

bool blood_mf37_enabled() {
    const char* e = std::getenv("BLOOD_MF37_GLM5NEXT_HOST_SCHEDULING_METADATA");
    return e != nullptr && std::string(e) == "1";
}
Mf37Status last_status() { return g_mf37_status; }
uint64_t call_count() { return g_mf37_calls.load(std::memory_order_relaxed); }

uint64_t blood_mla_scratch_units_n_top(int64_t kpool, uint64_t context, int64_t idx_top_k) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, (uint64_t) kpool);
    wr_u64(in.data(), 16, context);
    wr_u64(in.data(), 24, (uint64_t) idx_top_k);
    if (!mf37_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) kpool; (void) context; (void) idx_top_k; return 0;
#endif
}

uint64_t blood_fixed_units(uint64_t mla_scratch_units_val, uint64_t tokens, uint64_t kMlaRows, uint64_t kda_units_val) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, mla_scratch_units_val);
    wr_u64(in.data(), 16, tokens);
    wr_u64(in.data(), 24, kMlaRows);
    wr_u64(in.data(), 32, kda_units_val);
    if (!mf37_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) mla_scratch_units_val; (void) tokens; (void) kMlaRows; (void) kda_units_val; return 0;
#endif
}

uint64_t blood_fit_window(uint64_t fixed_units_run, uint64_t avail, uint64_t kMlaRows, uint64_t kKdaRows,
                          uint64_t max_chunk_val_a, uint64_t max_chunk_val_b) {
#ifdef _WIN32
    std::vector<uint8_t> in(56, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, fixed_units_run);
    wr_u64(in.data(), 16, avail);
    wr_u64(in.data(), 24, kMlaRows);
    wr_u64(in.data(), 32, kKdaRows);
    wr_u64(in.data(), 40, max_chunk_val_a);
    wr_u64(in.data(), 48, max_chunk_val_b);
    if (!mf37_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) fixed_units_run; (void) avail; (void) kMlaRows; (void) kKdaRows; (void) max_chunk_val_a; (void) max_chunk_val_b;
    return 0;
#endif
}

uint64_t blood_window_cost(uint64_t window_bytes_val, uint64_t fixed_units_val) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, window_bytes_val);
    wr_u64(in.data(), 16, fixed_units_val);
    if (!mf37_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) window_bytes_val; (void) fixed_units_val; return 0;
#endif
}

uint64_t blood_window_cap_need(uint64_t own, uint64_t one, uint64_t kMargin, uint64_t free_bytes) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, own);
    wr_u64(in.data(), 16, one);
    wr_u64(in.data(), 24, kMargin);
    wr_u64(in.data(), 32, free_bytes);
    if (!mf37_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) own; (void) one; (void) kMargin; (void) free_bytes; return 0;
#endif
}

uint64_t blood_check_fits_validate(uint64_t n_tokens, uint64_t cap) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, n_tokens);
    wr_u64(in.data(), 16, cap);
    if (!mf37_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) n_tokens; (void) cap; return 0;
#endif
}

uint64_t blood_pooled_rows_for(int64_t kpool, uint64_t positions, int64_t n_pools_val) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 6);
    wr_u64(in.data(), 8, (uint64_t) kpool);
    wr_u64(in.data(), 16, positions);
    wr_u64(in.data(), 24, (uint64_t) n_pools_val);
    if (!mf37_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) kpool; (void) positions; (void) n_pools_val; return 0;
#endif
}

}  // namespace basalt::core::mf37
