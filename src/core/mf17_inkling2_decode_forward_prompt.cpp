// src/core/mf17_inkling2_decode_forward_prompt.cpp - the MF17 Inkling-2-Mini true continuation / prefill / decode
// host control Blood ABI bridge. Loads blood_m193.dll once, packs each decision's flat input the pure Blood
// mf17_inkling2_decode_forward_prompt export expects and hands the decision back. The stock inkling2 session_decode.cpp
// (decode_window), session_prompt.cpp (prefill_chunk) and session_forward.cpp (refresh_tally, run_layer) consume it
// under BLOOD_MF17_INKLING2_DECODE_FORWARD_PROMPT=1; a missing DLL or a Blood error falls back to stock (safe).
#include "basalt/core/mf17_inkling2_decode_forward_prompt.hpp"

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

std::atomic<uint64_t> g_mf17_calls{0};
thread_local basalt::core::mf17::Mf17Status g_mf17_status = basalt::core::mf17::Mf17Status::Ok;

#ifdef _WIN32
typedef uint64_t (*Mf17Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
Mf17Fn g_mf17 = nullptr;
bool g_mf17_tried = false;
bool mf17_load(std::string& err) {
    if (g_mf17 != nullptr) return true;
    if (g_mf17_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_mf17_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_MF17_INKLING2_DECODE_FORWARD_PROMPT=1 but blood_m193.dll did not load"; return false; }
    g_mf17 = (Mf17Fn) GetProcAddress(h, "mf17_inkling2_decode_forward_prompt");
    if (g_mf17 == nullptr) { err = "blood_m193.dll is missing mf17_inkling2_decode_forward_prompt"; return false; }
    return true;
}
bool mf17_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    using basalt::core::mf17::Mf17Status;
    if (!mf17_load(err)) { g_mf17_status = Mf17Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_mf17(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_mf17_status = Mf17Status::Exc; err = "Blood mf17 dispatch threw"; return false;
    }
    if (rc == 0) {
        g_mf17_status = Mf17Status::Ok;
        g_mf17_calls.fetch_add(1, std::memory_order_relaxed);   // count only success (Ok).
        return true;
    }
    err.assign((char*) errbuf.data());
    if (rc == 2) {   // typed unsupported: stock fallback, NOT counted as success.
        if (err.empty()) err = "Blood mf17 typed unsupported";
        g_mf17_status = Mf17Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood mf17 plan failed";
    g_mf17_status = Mf17Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::mf17 {

bool blood_mf17_enabled() {
    const char* e = std::getenv("BLOOD_MF17_INKLING2_DECODE_FORWARD_PROMPT");
    return e != nullptr && std::string(e) == "1";
}
Mf17Status last_status() { return g_mf17_status; }
uint64_t call_count() { return g_mf17_calls.load(std::memory_order_relaxed); }

DecodeWindowCheck blood_decode_window_validate(int64_t n_tokens, int64_t pos, int64_t cells_valid, int64_t context,
                                               bool stale, bool pos_gt_0) {
#ifdef _WIN32
    std::vector<uint8_t> in(56, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, (uint64_t) n_tokens);
    wr_u64(in.data(), 16, (uint64_t) pos);
    wr_u64(in.data(), 24, (uint64_t) cells_valid);
    wr_u64(in.data(), 32, (uint64_t) context);
    wr_u64(in.data(), 40, stale ? 1 : 0);
    wr_u64(in.data(), 48, pos_gt_0 ? 1 : 0);
    DecodeWindowCheck r{false, 0};
    if (!mf17_run(in, out, err)) return r;
    r.ok = rd_u64(out.data(), 0) != 0;
    r.error_code = (int) rd_u64(out.data(), 8);
    return r;
#else
    (void) n_tokens; (void) pos; (void) cells_valid; (void) context; (void) stale; (void) pos_gt_0;
    return {false, 0};
#endif
}

PrefillChunkCheck blood_prefill_chunk_validate(int64_t pos, int64_t cells_valid, int64_t n_tokens, int64_t context,
                                               bool stale, bool pos_gt_0, bool beside, bool staged, bool piece_eq,
                                               bool grid) {
#ifdef _WIN32
    std::vector<uint8_t> in(88, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, (uint64_t) pos);
    wr_u64(in.data(), 16, (uint64_t) cells_valid);
    wr_u64(in.data(), 24, (uint64_t) n_tokens);
    wr_u64(in.data(), 32, (uint64_t) context);
    wr_u64(in.data(), 40, stale ? 1 : 0);
    wr_u64(in.data(), 48, pos_gt_0 ? 1 : 0);
    wr_u64(in.data(), 56, beside ? 1 : 0);
    wr_u64(in.data(), 64, staged ? 1 : 0);
    wr_u64(in.data(), 72, piece_eq ? 1 : 0);
    wr_u64(in.data(), 80, grid ? 1 : 0);
    PrefillChunkCheck r{false, 0};
    if (!mf17_run(in, out, err)) return r;
    r.ok = rd_u64(out.data(), 0) != 0;
    r.error_code = (int) rd_u64(out.data(), 8);
    return r;
#else
    (void) pos; (void) cells_valid; (void) n_tokens; (void) context; (void) stale; (void) pos_gt_0; (void) beside; (void) staged; (void) piece_eq; (void) grid;
    return {false, 0};
#endif
}

RefreshTallyCheck blood_refresh_tally_expert_pairs(uint64_t n_expert, bool tally_dirty, uint64_t tally_h_size) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, n_expert);
    wr_u64(in.data(), 16, tally_dirty ? 1 : 0);
    wr_u64(in.data(), 24, tally_h_size);
    RefreshTallyCheck r{false, 0};
    if (!mf17_run(in, out, err)) return r;
    r.ok = rd_u64(out.data(), 0) != 0;
    r.n = rd_u64(out.data(), 8);
    return r;
#else
    (void) n_expert; (void) tally_dirty; (void) tally_h_size; return {false, 0};
#endif
}

uint64_t blood_run_layer_rows(uint64_t rows, uint64_t E) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, rows);
    wr_u64(in.data(), 16, E);
    if (!mf17_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) rows; (void) E; return 0;
#endif
}

DecodeWindowChunksCheck blood_decode_window_chunks(int64_t n_tokens, int64_t kWindowRows) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, (uint64_t) n_tokens);
    wr_u64(in.data(), 16, (uint64_t) kWindowRows);
    DecodeWindowChunksCheck r{0, 0};
    if (!mf17_run(in, out, err)) return r;
    r.n_chunks = (int64_t) rd_u64(out.data(), 0);
    r.last_chunk_rows = (int64_t) rd_u64(out.data(), 8);
    return r;
#else
    (void) n_tokens; (void) kWindowRows; return {0, 0};
#endif
}

uint64_t blood_lookups_increment(uint64_t n, uint64_t n_used, uint64_t visits_size) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, n);
    wr_u64(in.data(), 16, n_used);
    wr_u64(in.data(), 24, visits_size);
    if (!mf17_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) n; (void) n_used; (void) visits_size; return 0;
#endif
}

}  // namespace basalt::core::mf17
