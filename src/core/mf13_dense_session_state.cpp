// src/core/mf13_dense_session_state.cpp - the MF13 Qwen3.8 dense runtime session state / continuation / cache
// lifecycle Blood ABI bridge. Loads blood_m193.dll once, packs each decision's flat input the pure Blood
// mf13_dense_session_state export expects and hands the decision back. The stock dense:: Session
// (session_state.cpp running_state / running_restored / cells_plan + session_decode.cpp decode_window + session.cpp
// init_state + session_internal.hpp max_window) consumes it under BLOOD_MF13_DENSE_SESSION_STATE=1; a missing DLL
// or a Blood error falls back to stock (safe).
#include "basalt/core/mf13_dense_session_state.hpp"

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

std::atomic<uint64_t> g_mf13_calls{0};
thread_local basalt::core::mf13::Mf13Status g_mf13_status = basalt::core::mf13::Mf13Status::Ok;

#ifdef _WIN32
typedef uint64_t (*Mf13Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
Mf13Fn g_mf13 = nullptr;
bool g_mf13_tried = false;
bool mf13_load(std::string& err) {
    if (g_mf13 != nullptr) return true;
    if (g_mf13_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_mf13_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_MF13_DENSE_SESSION_STATE=1 but blood_m193.dll did not load"; return false; }
    g_mf13 = (Mf13Fn) GetProcAddress(h, "mf13_dense_session_state");
    if (g_mf13 == nullptr) { err = "blood_m193.dll is missing mf13_dense_session_state"; return false; }
    return true;
}
bool mf13_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    using basalt::core::mf13::Mf13Status;
    if (!mf13_load(err)) { g_mf13_status = Mf13Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_mf13(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_mf13_status = Mf13Status::Exc; err = "Blood mf13 dispatch threw"; return false;
    }
    if (rc == 0) {
        g_mf13_status = Mf13Status::Ok;
        g_mf13_calls.fetch_add(1, std::memory_order_relaxed);   // count only success (Ok).
        return true;
    }
    err.assign((char*) errbuf.data());
    if (rc == 2) {   // typed unsupported: stock fallback, NOT counted as success.
        if (err.empty()) err = "Blood mf13 typed unsupported";
        g_mf13_status = Mf13Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood mf13 plan failed";
    g_mf13_status = Mf13Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::mf13 {

bool blood_mf13_enabled() {
    const char* e = std::getenv("BLOOD_MF13_DENSE_SESSION_STATE");
    return e != nullptr && std::string(e) == "1";
}
Mf13Status last_status() { return g_mf13_status; }
uint64_t call_count() { return g_mf13_calls.load(std::memory_order_relaxed); }

RunningStateCheck blood_running_state_validate(int64_t pos, int64_t cells_valid, uint64_t n_gdn, uint64_t gdn_floats,
                                                uint64_t n_embd, bool block, int64_t dflash_window, int64_t dctx_cap,
                                                int64_t dctx_from) {
#ifdef _WIN32
    std::vector<uint8_t> in(80, 0), out(40, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, (uint64_t) pos);
    wr_u64(in.data(), 16, (uint64_t) cells_valid);
    wr_u64(in.data(), 24, n_gdn);
    wr_u64(in.data(), 32, gdn_floats);
    wr_u64(in.data(), 40, n_embd);
    wr_u64(in.data(), 48, block ? 1 : 0);
    wr_u64(in.data(), 56, (uint64_t) dflash_window);
    wr_u64(in.data(), 64, (uint64_t) dctx_cap);
    wr_u64(in.data(), 72, (uint64_t) dctx_from);
    RunningStateCheck r{false, 0, 0, 0, 0};
    if (!mf13_run(in, out, err)) return r;
    r.ok = rd_u64(out.data(), 0) != 0;
    r.error_code = (int) rd_u64(out.data(), 8);
    r.valid = (int64_t) rd_u64(out.data(), 16);
    r.gdn_bytes = rd_u64(out.data(), 24);
    r.drafter_bytes = rd_u64(out.data(), 32);
    return r;
#else
    (void) pos; (void) cells_valid; (void) n_gdn; (void) gdn_floats; (void) n_embd; (void) block; (void) dflash_window; (void) dctx_cap; (void) dctx_from;
    return {false, 0, 0, 0, 0};
#endif
}

RestoredCheck blood_running_restored_validate(int64_t pos, int64_t cells_valid, int64_t h1, int64_t h3, int64_t W,
                                               bool coordinates, int64_t h7) {
#ifdef _WIN32
    std::vector<uint8_t> in(64, 0), out(32, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, (uint64_t) pos);
    wr_u64(in.data(), 16, (uint64_t) cells_valid);
    wr_u64(in.data(), 24, (uint64_t) h1);
    wr_u64(in.data(), 32, (uint64_t) h3);
    wr_u64(in.data(), 40, (uint64_t) W);
    wr_u64(in.data(), 48, coordinates ? 1 : 0);
    wr_u64(in.data(), 56, (uint64_t) h7);
    RestoredCheck r{false, 0, 0, 0};
    if (!mf13_run(in, out, err)) return r;
    r.ok = rd_u64(out.data(), 0) != 0;
    r.error_code = (int) rd_u64(out.data(), 8);
    r.cells_valid_out = (int64_t) rd_u64(out.data(), 16);
    r.dctx_from = (int64_t) rd_u64(out.data(), 24);
    return r;
#else
    (void) pos; (void) cells_valid; (void) h1; (void) h3; (void) W; (void) coordinates; (void) h7;
    return {false, 0, 0, 0};
#endif
}

CellsPlanCheck blood_cells_plan_validate(int64_t positions, int64_t from_cells_valid, int64_t max_context,
                                          bool drafter_match, bool block_match, bool dctx_cap_match) {
#ifdef _WIN32
    std::vector<uint8_t> in(56, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, (uint64_t) positions);
    wr_u64(in.data(), 16, (uint64_t) from_cells_valid);
    wr_u64(in.data(), 24, (uint64_t) max_context);
    wr_u64(in.data(), 32, drafter_match ? 1 : 0);
    wr_u64(in.data(), 40, block_match ? 1 : 0);
    wr_u64(in.data(), 48, dctx_cap_match ? 1 : 0);
    CellsPlanCheck r{false, 0};
    if (!mf13_run(in, out, err)) return r;
    r.ok = rd_u64(out.data(), 0) != 0;
    r.error_code = (int) rd_u64(out.data(), 8);
    return r;
#else
    (void) positions; (void) from_cells_valid; (void) max_context; (void) drafter_match; (void) block_match; (void) dctx_cap_match;
    return {false, 0};
#endif
}

DecodeWindowCheck blood_decode_window_validate(int64_t n_tokens, int64_t pos, int64_t max_context, int64_t kWindow) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(24, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, (uint64_t) n_tokens);
    wr_u64(in.data(), 16, (uint64_t) pos);
    wr_u64(in.data(), 24, (uint64_t) max_context);
    wr_u64(in.data(), 32, (uint64_t) kWindow);
    DecodeWindowCheck r{false, 0, 0};
    if (!mf13_run(in, out, err)) return r;
    r.ok = rd_u64(out.data(), 0) != 0;
    r.error_code = (int) rd_u64(out.data(), 8);
    r.kv_back_pos = (int64_t) rd_u64(out.data(), 16);
    return r;
#else
    (void) n_tokens; (void) pos; (void) max_context; (void) kWindow;
    return {false, 0, 0};
#endif
}

uint64_t blood_session_device_bytes(uint64_t session_bytes_val, bool alt, uint64_t ng, uint64_t gdn_floats,
                                     uint64_t blockbytes) {
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, session_bytes_val);
    wr_u64(in.data(), 16, alt ? 1 : 0);
    wr_u64(in.data(), 24, ng);
    wr_u64(in.data(), 32, gdn_floats);
    wr_u64(in.data(), 40, blockbytes);
    if (!mf13_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) session_bytes_val; (void) alt; (void) ng; (void) gdn_floats; (void) blockbytes; return 0;
#endif
}

int blood_max_window(bool block_or_drafter, int64_t spec, int64_t kWindow) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, block_or_drafter ? 1 : 0);
    wr_u64(in.data(), 16, (uint64_t) spec);
    wr_u64(in.data(), 24, (uint64_t) kWindow);
    if (!mf13_run(in, out, err)) return 0;
    return (int) (int64_t) rd_u64(out.data(), 0);
#else
    (void) block_or_drafter; (void) spec; (void) kWindow; return 0;
#endif
}

}  // namespace basalt::core::mf13
