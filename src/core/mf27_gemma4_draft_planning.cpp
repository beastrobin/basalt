// src/core/mf27_gemma4_draft_planning.cpp - the MF27 Gemma4 draft planning Blood ABI bridge. Loads blood_m193.dll
// once, packs each mode's flat input the pure Blood mf27_gemma4_draft_planning export expects and hands the decision
// back. The stock gemma4 session_decode.cpp draft_begin / draft_end + session_forward.cpp draft_chain consume it under
// BLOOD_MF27_GEMMA4_DRAFT_PLANNING=1; a missing DLL or a Blood error falls back to stock (safe).
#include "basalt/core/mf27_gemma4_draft_planning.hpp"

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

std::atomic<uint64_t> g_mf27_calls{0};
thread_local basalt::core::mf27::Mf27Status g_mf27_status = basalt::core::mf27::Mf27Status::Ok;

#ifdef _WIN32
typedef uint64_t (*Mf27Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
Mf27Fn g_mf27 = nullptr;
bool g_mf27_tried = false;
bool mf27_load(std::string& err) {
    if (g_mf27 != nullptr) return true;
    if (g_mf27_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_mf27_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_MF27_GEMMA4_DRAFT_PLANNING=1 but blood_m193.dll did not load"; return false; }
    g_mf27 = (Mf27Fn) GetProcAddress(h, "mf27_gemma4_draft_planning");
    if (g_mf27 == nullptr) { err = "blood_m193.dll is missing mf27_gemma4_draft_planning"; return false; }
    return true;
}
bool mf27_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    using basalt::core::mf27::Mf27Status;
    if (!mf27_load(err)) { g_mf27_status = Mf27Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_mf27(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_mf27_status = Mf27Status::Exc; err = "Blood mf27 dispatch threw"; return false;
    }
    if (rc == 0) {
        g_mf27_status = Mf27Status::Ok;
        g_mf27_calls.fetch_add(1, std::memory_order_relaxed);   // count only success (Ok).
        return true;
    }
    err.assign((char*) errbuf.data());
    if (rc == 2) {   // typed unsupported: stock fallback, NOT counted as success.
        if (err.empty()) err = "Blood mf27 typed unsupported";
        g_mf27_status = Mf27Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood mf27 plan failed";
    g_mf27_status = Mf27Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::mf27 {

bool blood_mf27_enabled() {
    const char* e = std::getenv("BLOOD_MF27_GEMMA4_DRAFT_PLANNING");
    return e != nullptr && std::string(e) == "1";
}
Mf27Status last_status() { return g_mf27_status; }
uint64_t call_count() { return g_mf27_calls.load(std::memory_order_relaxed); }

DraftBeginClampCheck blood_draft_begin_clamp(bool has_drafter, int64_t n, int64_t k_rows, int64_t pos, int64_t win_pos,
                                             int64_t win_rows) {
#ifdef _WIN32
    std::vector<uint8_t> in(56, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, has_drafter ? 1 : 0);
    wr_u64(in.data(), 16, (uint64_t) n);
    wr_u64(in.data(), 24, (uint64_t) k_rows);
    wr_u64(in.data(), 32, (uint64_t) pos);
    wr_u64(in.data(), 40, (uint64_t) win_pos);
    wr_u64(in.data(), 48, (uint64_t) win_rows);
    DraftBeginClampCheck r{0, 0};
    if (!mf27_run(in, out, err)) return r;
    r.n_out = rd_u64(out.data(), 0);
    r.error_code = (int) rd_u64(out.data(), 8);
    return r;
#else
    (void) has_drafter; (void) n; (void) k_rows; (void) pos; (void) win_pos; (void) win_rows; return {0, 0};
#endif
}

uint64_t blood_draft_begin_io_fill(int64_t pos, uint64_t anchor, uint64_t j) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, (uint64_t) pos);
    wr_u64(in.data(), 16, anchor);
    wr_u64(in.data(), 24, j);
    if (!mf27_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) pos; (void) anchor; (void) j; return 0;
#endif
}

DraftChainGridCheck blood_draft_chain_grid(uint64_t j, uint64_t k_logprob_stride) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(24, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, j);
    wr_u64(in.data(), 16, k_logprob_stride);
    DraftChainGridCheck r{0, 0, 0};
    if (!mf27_run(in, out, err)) return r;
    r.embed_off = rd_u64(out.data(), 0);
    r.pick_off = rd_u64(out.data(), 8);
    r.lp_off = rd_u64(out.data(), 16);
    return r;
#else
    (void) j; (void) k_logprob_stride; return {0, 0, 0};
#endif
}

DraftEndReadCheck blood_draft_end_read(bool has_drafter, int64_t pending, int64_t max_n, uint64_t k_logprob_stride,
                                       uint64_t i) {
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(32, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, has_drafter ? 1 : 0);
    wr_u64(in.data(), 16, (uint64_t) pending);
    wr_u64(in.data(), 24, (uint64_t) max_n);
    wr_u64(in.data(), 32, k_logprob_stride);
    wr_u64(in.data(), 40, i);
    DraftEndReadCheck r{0, 0, 0, 0};
    if (!mf27_run(in, out, err)) return r;
    r.n_out = rd_u64(out.data(), 0);
    r.ids_off = rd_u64(out.data(), 8);
    r.conf_form = rd_u64(out.data(), 16);
    r.error_code = (int) rd_u64(out.data(), 24);
    return r;
#else
    (void) has_drafter; (void) pending; (void) max_n; (void) k_logprob_stride; (void) i; return {0, 0, 0, 0};
#endif
}

uint64_t blood_draft_graph_dispatch(bool has_graph, bool is_direct, bool is_nocapture) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, has_graph ? 1 : 0);
    wr_u64(in.data(), 16, is_direct ? 1 : 0);
    wr_u64(in.data(), 24, is_nocapture ? 1 : 0);
    if (!mf27_run(in, out, err)) return 2;
    return rd_u64(out.data(), 0);
#else
    (void) has_graph; (void) is_direct; (void) is_nocapture; return 2;
#endif
}

uint64_t blood_draft_layer_qd(uint64_t n_head, uint64_t hd) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, n_head);
    wr_u64(in.data(), 16, hd);
    if (!mf27_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) n_head; (void) hd; return 0;
#endif
}

}  // namespace basalt::core::mf27
