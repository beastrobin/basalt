// src/core/mf16_inkling2_session_state.cpp - the MF16 Inkling-2-Mini actual session state / checkpoint / KV restore
// Blood ABI bridge. Loads blood_m193.dll once, packs each decision's flat input the pure Blood
// mf16_inkling2_session_state export expects and hands the decision back. The stock inkling2 session_state.cpp
// (caches_usable / count_backed / drop_stale_read_ahead / ensure_positions / running_state / cells_bytes) consumes it
// under BLOOD_MF16_INKLING2_SESSION_STATE=1; a missing DLL or a Blood error falls back to stock (safe).
#include "basalt/core/mf16_inkling2_session_state.hpp"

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

std::atomic<uint64_t> g_mf16_calls{0};
thread_local basalt::core::mf16::Mf16Status g_mf16_status = basalt::core::mf16::Mf16Status::Ok;

#ifdef _WIN32
typedef uint64_t (*Mf16Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
Mf16Fn g_mf16 = nullptr;
bool g_mf16_tried = false;
bool mf16_load(std::string& err) {
    if (g_mf16 != nullptr) return true;
    if (g_mf16_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_mf16_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_MF16_INKLING2_SESSION_STATE=1 but blood_m193.dll did not load"; return false; }
    g_mf16 = (Mf16Fn) GetProcAddress(h, "mf16_inkling2_session_state");
    if (g_mf16 == nullptr) { err = "blood_m193.dll is missing mf16_inkling2_session_state"; return false; }
    return true;
}
bool mf16_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    using basalt::core::mf16::Mf16Status;
    if (!mf16_load(err)) { g_mf16_status = Mf16Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_mf16(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_mf16_status = Mf16Status::Exc; err = "Blood mf16 dispatch threw"; return false;
    }
    if (rc == 0) {
        g_mf16_status = Mf16Status::Ok;
        g_mf16_calls.fetch_add(1, std::memory_order_relaxed);   // count only success (Ok).
        return true;
    }
    err.assign((char*) errbuf.data());
    if (rc == 2) {   // typed unsupported: stock fallback, NOT counted as success.
        if (err.empty()) err = "Blood mf16 typed unsupported";
        g_mf16_status = Mf16Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood mf16 plan failed";
    g_mf16_status = Mf16Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::mf16 {

bool blood_mf16_enabled() {
    const char* e = std::getenv("BLOOD_MF16_INKLING2_SESSION_STATE");
    return e != nullptr && std::string(e) == "1";
}
Mf16Status last_status() { return g_mf16_status; }
uint64_t call_count() { return g_mf16_calls.load(std::memory_order_relaxed); }

bool blood_caches_usable(bool dspark_usable, uint64_t n_pooled, uint64_t pooled_usable) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, dspark_usable ? 1 : 0);
    wr_u64(in.data(), 16, n_pooled);
    wr_u64(in.data(), 24, pooled_usable);
    if (!mf16_run(in, out, err)) return false;
    return rd_u64(out.data(), 0) != 0;
#else
    (void) dspark_usable; (void) n_pooled; (void) pooled_usable; return false;
#endif
}

int64_t blood_count_backed(int64_t context, uint64_t n_pooled, uint64_t cell_backing, uint64_t position_bytes,
                           bool dspark_on, int64_t dspark_backed_cells, int64_t kDsBlock) {
#ifdef _WIN32
    std::vector<uint8_t> in(64, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, (uint64_t) context);
    wr_u64(in.data(), 16, n_pooled);
    wr_u64(in.data(), 24, cell_backing);
    wr_u64(in.data(), 32, position_bytes);
    wr_u64(in.data(), 40, dspark_on ? 1 : 0);
    wr_u64(in.data(), 48, (uint64_t) dspark_backed_cells);
    wr_u64(in.data(), 56, (uint64_t) kDsBlock);
    if (!mf16_run(in, out, err)) return 0;
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) context; (void) n_pooled; (void) cell_backing; (void) position_bytes; (void) dspark_on; (void) dspark_backed_cells; (void) kDsBlock; return 0;
#endif
}

uint64_t blood_drop_stale_read_ahead(uint64_t visits) {
#ifdef _WIN32
    std::vector<uint8_t> in(16, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, visits);
    if (!mf16_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) visits; return 0;
#endif
}

EnsurePositionsCheck blood_ensure_positions_target(int64_t positions, int64_t backed, int64_t context, int64_t kv_step) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, (uint64_t) positions);
    wr_u64(in.data(), 16, (uint64_t) backed);
    wr_u64(in.data(), 24, (uint64_t) context);
    wr_u64(in.data(), 32, (uint64_t) kv_step);
    EnsurePositionsCheck r{false, 0};
    if (!mf16_run(in, out, err)) return r;
    r.ok = rd_u64(out.data(), 0) != 0;
    r.target = (int64_t) rd_u64(out.data(), 8);
    return r;
#else
    (void) positions; (void) backed; (void) context; (void) kv_step; return {false, 0};
#endif
}

RunningStateCheck blood_running_state_validate(int64_t pos, int64_t context, int64_t cells_valid, bool save,
                                               bool stale, int64_t hist_size, int64_t kWindowRows) {
#ifdef _WIN32
    std::vector<uint8_t> in(64, 0), out(24, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, (uint64_t) pos);
    wr_u64(in.data(), 16, (uint64_t) context);
    wr_u64(in.data(), 24, (uint64_t) cells_valid);
    wr_u64(in.data(), 32, save ? 1 : 0);
    wr_u64(in.data(), 40, stale ? 1 : 0);
    wr_u64(in.data(), 48, (uint64_t) hist_size);
    wr_u64(in.data(), 56, (uint64_t) kWindowRows);
    RunningStateCheck r{false, 0, 0};
    if (!mf16_run(in, out, err)) return r;
    r.ok = rd_u64(out.data(), 0) != 0;
    r.error_code = (int) rd_u64(out.data(), 8);
    r.error_kind = (int) rd_u64(out.data(), 16);
    return r;
#else
    (void) pos; (void) context; (void) cells_valid; (void) save; (void) stale; (void) hist_size; (void) kWindowRows;
    return {false, 0, 0};
#endif
}

uint64_t blood_cells_bytes(int64_t positions, uint64_t n_full_visits, uint64_t cell_bytes,
                           uint64_t dspark_cells_bytes) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, (uint64_t) positions);
    wr_u64(in.data(), 16, n_full_visits);
    wr_u64(in.data(), 24, cell_bytes);
    wr_u64(in.data(), 32, dspark_cells_bytes);
    if (!mf16_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) positions; (void) n_full_visits; (void) cell_bytes; (void) dspark_cells_bytes; return 0;
#endif
}

}  // namespace basalt::core::mf16
