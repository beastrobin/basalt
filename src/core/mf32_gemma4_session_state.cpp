// src/core/mf32_gemma4_session_state.cpp - the MF32 Gemma4 remaining actual session host state decisions Blood ABI bridge.
// Loads blood_m193.dll once, packs each mode's flat input the pure Blood mf32_gemma4_session_state export expects and
// hands the decision back. The stock gemma4 session_state.cpp running_bytes / cells_plan validate + session.cpp
// Session::init segment caches cap / logit_tap_bytes / pool_cells validate / attach_bytes consume it under
// BLOOD_MF32_GEMMA4_SESSION_STATE=1; a missing DLL or a Blood error falls back to stock (safe).
#include "basalt/core/mf32_gemma4_session_state.hpp"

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

std::atomic<uint64_t> g_mf32_calls{0};
thread_local basalt::core::mf32::Mf32Status g_mf32_status = basalt::core::mf32::Mf32Status::Ok;

#ifdef _WIN32
typedef uint64_t (*Mf32Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
Mf32Fn g_mf32 = nullptr;
bool g_mf32_tried = false;
bool mf32_load(std::string& err) {
    if (g_mf32 != nullptr) return true;
    if (g_mf32_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_mf32_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_MF32_GEMMA4_SESSION_STATE=1 but blood_m193.dll did not load"; return false; }
    g_mf32 = (Mf32Fn) GetProcAddress(h, "mf32_gemma4_session_state");
    if (g_mf32 == nullptr) { err = "blood_m193.dll is missing mf32_gemma4_session_state"; return false; }
    return true;
}
bool mf32_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    using basalt::core::mf32::Mf32Status;
    if (!mf32_load(err)) { g_mf32_status = Mf32Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_mf32(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_mf32_status = Mf32Status::Exc; err = "Blood mf32 dispatch threw"; return false;
    }
    if (rc == 0) {
        g_mf32_status = Mf32Status::Ok;
        g_mf32_calls.fetch_add(1, std::memory_order_relaxed);   // count only success (Ok).
        return true;
    }
    err.assign((char*) errbuf.data());
    if (rc == 2) {   // typed unsupported: stock fallback, NOT counted as success.
        if (err.empty()) err = "Blood mf32 typed unsupported";
        g_mf32_status = Mf32Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood mf32 plan failed";
    g_mf32_status = Mf32Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::mf32 {

bool blood_mf32_enabled() {
    const char* e = std::getenv("BLOOD_MF32_GEMMA4_SESSION_STATE");
    return e != nullptr && std::string(e) == "1";
}
Mf32Status last_status() { return g_mf32_status; }
uint64_t call_count() { return g_mf32_calls.load(std::memory_order_relaxed); }

uint64_t blood_running_bytes_one(uint64_t window, uint64_t cs, uint64_t cell_bytes) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, window);
    wr_u64(in.data(), 16, cs);
    wr_u64(in.data(), 24, cell_bytes);
    if (!mf32_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) window; (void) cs; (void) cell_bytes; return 0;
#endif
}

uint64_t blood_session_init_seg_cap(int64_t window, uint64_t k_chunk, uint64_t context) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, (uint64_t) window);
    wr_u64(in.data(), 16, k_chunk);
    wr_u64(in.data(), 24, context);
    if (!mf32_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) window; (void) k_chunk; (void) context; return 0;
#endif
}

SessionInitLogitTapBytesCheck blood_session_init_logit_tap_bytes(uint64_t k_rows, uint64_t n_vocab, uint64_t n_embd,
                                                                 bool drafter) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, k_rows);
    wr_u64(in.data(), 16, n_vocab);
    wr_u64(in.data(), 24, n_embd);
    wr_u64(in.data(), 32, drafter ? 1 : 0);
    SessionInitLogitTapBytesCheck r{0, 0};
    if (!mf32_run(in, out, err)) return r;
    r.logit_bytes = rd_u64(out.data(), 0);
    r.tap_bytes = rd_u64(out.data(), 8);
    return r;
#else
    (void) k_rows; (void) n_vocab; (void) n_embd; (void) drafter; return {0, 0};
#endif
}

PoolCellsValidateCheck blood_pool_cells_validate(bool full_not_empty, uint64_t full_cs, bool ring_not_empty,
                                                 uint64_t ring_cs) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, full_not_empty ? 1 : 0);
    wr_u64(in.data(), 16, full_cs);
    wr_u64(in.data(), 24, ring_not_empty ? 1 : 0);
    wr_u64(in.data(), 32, ring_cs);
    PoolCellsValidateCheck r{false, 0};
    if (!mf32_run(in, out, err)) return r;
    r.ok = rd_u64(out.data(), 0) != 0;
    r.error_code = (int) rd_u64(out.data(), 8);
    return r;
#else
    (void) full_not_empty; (void) full_cs; (void) ring_not_empty; (void) ring_cs; return {false, 0};
#endif
}

uint64_t blood_attach_bytes_one(uint64_t shared_bytes, uint64_t prompt_bytes, uint64_t drafter_bytes) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, shared_bytes);
    wr_u64(in.data(), 16, prompt_bytes);
    wr_u64(in.data(), 24, drafter_bytes);
    if (!mf32_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) shared_bytes; (void) prompt_bytes; (void) drafter_bytes; return 0;
#endif
}

uint64_t blood_cells_plan_validate(bool same, bool caches_neq, bool pooled_not_usable, bool from_pooled_not_usable) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, same ? 1 : 0);
    wr_u64(in.data(), 16, caches_neq ? 1 : 0);
    wr_u64(in.data(), 24, pooled_not_usable ? 1 : 0);
    wr_u64(in.data(), 32, from_pooled_not_usable ? 1 : 0);
    if (!mf32_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) same; (void) caches_neq; (void) pooled_not_usable; (void) from_pooled_not_usable; return 0;
#endif
}

}  // namespace basalt::core::mf32
