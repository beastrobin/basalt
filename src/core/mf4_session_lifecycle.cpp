// src/core/mf4_session_lifecycle.cpp - the MF4 Gemma 4 / Muse session lifecycle state machine Blood ABI bridge.
// Loads blood_m193.dll once, packs each decision's flat input the pure Blood mf4_session_lifecycle export expects
// and hands the decision back. The stock gemma4 session_state.cpp / session_decode.cpp consume it under
// BLOOD_MF4_SESSION_LIFECYCLE=1; a missing DLL or a Blood error falls back to stock (safe).
#include "basalt/core/mf4_session_lifecycle.hpp"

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

std::atomic<uint64_t> g_mf4_calls{0};
thread_local basalt::core::mf4::Mf4Status g_mf4_status = basalt::core::mf4::Mf4Status::Ok;

#ifdef _WIN32
typedef uint64_t (*Mf4Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
Mf4Fn g_mf4 = nullptr;
bool g_mf4_tried = false;
bool mf4_load(std::string& err) {
    if (g_mf4 != nullptr) return true;
    if (g_mf4_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_mf4_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_MF4_SESSION_LIFECYCLE=1 but blood_m193.dll did not load"; return false; }
    g_mf4 = (Mf4Fn) GetProcAddress(h, "mf4_session_lifecycle");
    if (g_mf4 == nullptr) { err = "blood_m193.dll is missing mf4_session_lifecycle"; return false; }
    return true;
}
bool mf4_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err, size_t expect_out = 0) {
    using basalt::core::mf4::Mf4Status;
    if (!mf4_load(err)) { g_mf4_status = Mf4Status::DllFail; return false; }
    if (expect_out != 0 && out.size() < expect_out) { g_mf4_status = Mf4Status::Truncated; return false; }   // M284 sync: truncated output -> stock fallback
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_mf4(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_mf4_status = Mf4Status::Exc; err = "Blood mf4 dispatch threw"; return false;
    }
    if (rc == 0) {
        g_mf4_status = Mf4Status::Ok;
        g_mf4_calls.fetch_add(1, std::memory_order_relaxed);   // count only success (Ok).
        return true;
    }
    err.assign((char*) errbuf.data());
    if (rc == 2) {   // typed unsupported: stock fallback, NOT counted as success.
        if (err.empty()) err = "Blood mf4 typed unsupported";
        g_mf4_status = Mf4Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood mf4 plan failed";
    g_mf4_status = Mf4Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::mf4 {

bool blood_mf4_enabled() {
    const char* e = std::getenv("BLOOD_MF4_SESSION_LIFECYCLE");
    return e != nullptr && std::string(e) == "1";
}
Mf4Status last_status() { return g_mf4_status; }
uint64_t call_count() { return g_mf4_calls.load(std::memory_order_relaxed); }

int blood_checkpoint_validate(int64_t pos, int64_t context, int64_t cells_valid, int64_t hist_size, int k_chunk,
                              bool stale, bool save) {
#ifdef _WIN32
    std::vector<uint8_t> in(64, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, (uint64_t) pos);
    wr_u64(in.data(), 16, (uint64_t) context);
    wr_u64(in.data(), 24, (uint64_t) cells_valid);
    wr_u64(in.data(), 32, (uint64_t) hist_size);
    wr_u64(in.data(), 40, (uint64_t) k_chunk);
    wr_u64(in.data(), 48, stale ? 1 : 0);
    wr_u64(in.data(), 56, save ? 1 : 0);
    if (!mf4_run(in, out, err, 8)) return -1;   // fallback: the consumer uses the stock formula.
    return (int) rd_u64(out.data(), 0);
#else
    (void) pos; (void) context; (void) cells_valid; (void) hist_size; (void) k_chunk; (void) stale; (void) save; return -1;
#endif
}

RingRegion blood_ring_checkpoint(int64_t pos, int64_t window, int64_t cap, int64_t cs, bool held_only) {
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(56, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, (uint64_t) pos);
    wr_u64(in.data(), 16, (uint64_t) window);
    wr_u64(in.data(), 24, (uint64_t) cap);
    wr_u64(in.data(), 32, (uint64_t) cs);
    wr_u64(in.data(), 40, held_only ? 1 : 0);
    RingRegion r;
    if (!mf4_run(in, out, err, 56)) return r;
    r.first = (int64_t) rd_u64(out.data(), 0);
    r.run = (int64_t) rd_u64(out.data(), 8);
    r.n_regions = (int) rd_u64(out.data(), 16);
    r.off1 = rd_u64(out.data(), 24);
    r.size1 = rd_u64(out.data(), 32);
    r.off2 = rd_u64(out.data(), 40);
    r.size2 = rd_u64(out.data(), 48);
    return r;
#else
    (void) pos; (void) window; (void) cap; (void) cs; (void) held_only; return {};
#endif
}

RestoreReset blood_restore_reset(int64_t pos, int64_t cells_valid) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(48, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, (uint64_t) pos);
    wr_u64(in.data(), 16, (uint64_t) cells_valid);
    RestoreReset r;
    if (!mf4_run(in, out, err, 48)) return r;
    r.error = (int) rd_u64(out.data(), 0);
    r.cells_valid = (int64_t) rd_u64(out.data(), 8);
    r.hist_resize = (int64_t) rd_u64(out.data(), 16);
    r.win_rows = (int) rd_u64(out.data(), 24);
    r.ds_pending = (int) rd_u64(out.data(), 32);
    r.stale = rd_u64(out.data(), 40) != 0;
    return r;
#else
    (void) pos; (void) cells_valid; return {};
#endif
}

bool blood_cells_copy_plan(int64_t positions, int64_t context, int64_t cells_valid, int64_t cap, bool pooled_empty,
                           int64_t pooled_backed) {
#ifdef _WIN32
    std::vector<uint8_t> in(56, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, (uint64_t) positions);
    wr_u64(in.data(), 16, (uint64_t) context);
    wr_u64(in.data(), 24, (uint64_t) cells_valid);
    wr_u64(in.data(), 32, (uint64_t) cap);
    wr_u64(in.data(), 40, pooled_empty ? 1 : 0);
    wr_u64(in.data(), 48, (uint64_t) pooled_backed);
    if (!mf4_run(in, out, err, 8)) return false;
    return rd_u64(out.data(), 0) != 0;
#else
    (void) positions; (void) context; (void) cells_valid; (void) cap; (void) pooled_empty; (void) pooled_backed; return false;
#endif
}

uint64_t blood_cell_bytes(int n_kv, int hd, int kv_type) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, (uint64_t) n_kv);
    wr_u64(in.data(), 16, (uint64_t) hd);
    wr_u64(in.data(), 24, (uint64_t) kv_type);
    if (!mf4_run(in, out, err, 8)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) n_kv; (void) hd; (void) kv_type; return 0;
#endif
}

int blood_cell_format(int kv_type) {
#ifdef _WIN32
    std::vector<uint8_t> in(16, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, (uint64_t) kv_type);
    if (!mf4_run(in, out, err, 8)) return -1;
    return (int) rd_u64(out.data(), 0);
#else
    (void) kv_type; return -1;
#endif
}

int blood_decode_window_validate(int64_t pos, int64_t cells_valid, bool stale) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 6);
    wr_u64(in.data(), 8, (uint64_t) pos);
    wr_u64(in.data(), 16, (uint64_t) cells_valid);
    wr_u64(in.data(), 24, stale ? 1 : 0);
    if (!mf4_run(in, out, err, 8)) return -1;
    return (int) rd_u64(out.data(), 0);
#else
    (void) pos; (void) cells_valid; (void) stale; return -1;
#endif
}

}  // namespace basalt::core::mf4
