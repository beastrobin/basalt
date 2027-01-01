// src/core/mf18_ernie55_decode_forward_prompt.cpp - the MF18 ERNIE-5.5-Flash true continuation / prefill / decode
// host control Blood ABI bridge. Loads blood_m193.dll once, packs each decision's flat input the pure Blood
// mf18_ernie55_decode_forward_prompt export expects and hands the decision back. The stock ernie55 session_decode.cpp
// (decode_window, draft_end, prefill_chunk), session_forward.cpp (forward_part) and session_prompt.cpp
// (make_prompt_bufs) consume it under BLOOD_MF18_ERNIE55_DECODE_FORWARD_PROMPT=1; a missing DLL or a Blood error
// falls back to stock (safe).
#include "basalt/core/mf18_ernie55_decode_forward_prompt.hpp"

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

std::atomic<uint64_t> g_mf18_calls{0};
thread_local basalt::core::mf18::Mf18Status g_mf18_status = basalt::core::mf18::Mf18Status::Ok;

#ifdef _WIN32
typedef uint64_t (*Mf18Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
Mf18Fn g_mf18 = nullptr;
bool g_mf18_tried = false;
bool mf18_load(std::string& err) {
    if (g_mf18 != nullptr) return true;
    if (g_mf18_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_mf18_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_MF18_ERNIE55_DECODE_FORWARD_PROMPT=1 but blood_m193.dll did not load"; return false; }
    g_mf18 = (Mf18Fn) GetProcAddress(h, "mf18_ernie55_decode_forward_prompt");
    if (g_mf18 == nullptr) { err = "blood_m193.dll is missing mf18_ernie55_decode_forward_prompt"; return false; }
    return true;
}
bool mf18_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    using basalt::core::mf18::Mf18Status;
    if (!mf18_load(err)) { g_mf18_status = Mf18Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_mf18(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_mf18_status = Mf18Status::Exc; err = "Blood mf18 dispatch threw"; return false;
    }
    if (rc == 0) {
        g_mf18_status = Mf18Status::Ok;
        g_mf18_calls.fetch_add(1, std::memory_order_relaxed);   // count only success (Ok).
        return true;
    }
    err.assign((char*) errbuf.data());
    if (rc == 2) {   // typed unsupported: stock fallback, NOT counted as success.
        if (err.empty()) err = "Blood mf18 typed unsupported";
        g_mf18_status = Mf18Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood mf18 plan failed";
    g_mf18_status = Mf18Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::mf18 {

bool blood_mf18_enabled() {
    const char* e = std::getenv("BLOOD_MF18_ERNIE55_DECODE_FORWARD_PROMPT");
    return e != nullptr && std::string(e) == "1";
}
Mf18Status last_status() { return g_mf18_status; }
uint64_t call_count() { return g_mf18_calls.load(std::memory_order_relaxed); }

DecodeWindowCheck blood_decode_window_validate(int64_t n_tokens, int64_t pos, int64_t context, int64_t kMaxDecodeWindow) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, (uint64_t) n_tokens);
    wr_u64(in.data(), 16, (uint64_t) pos);
    wr_u64(in.data(), 24, (uint64_t) context);
    wr_u64(in.data(), 32, (uint64_t) kMaxDecodeWindow);
    DecodeWindowCheck r{false, 0};
    if (!mf18_run(in, out, err)) return r;
    r.ok = rd_u64(out.data(), 0) != 0;
    r.error_code = (int) rd_u64(out.data(), 8);
    return r;
#else
    (void) n_tokens; (void) pos; (void) context; (void) kMaxDecodeWindow; return {false, 0};
#endif
}

DraftEndCheck blood_draft_end_validate(bool drafter_on, bool draft_pending, int64_t max_n, int64_t last_draft_n) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(24, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, drafter_on ? 1 : 0);
    wr_u64(in.data(), 16, draft_pending ? 1 : 0);
    wr_u64(in.data(), 24, (uint64_t) max_n);
    wr_u64(in.data(), 32, (uint64_t) last_draft_n);
    DraftEndCheck r{false, 0, 0};
    if (!mf18_run(in, out, err)) return r;
    r.ok = rd_u64(out.data(), 0) != 0;
    r.error_code = (int) rd_u64(out.data(), 8);
    r.n = (int64_t) rd_u64(out.data(), 16);
    return r;
#else
    (void) drafter_on; (void) draft_pending; (void) max_n; (void) last_draft_n; return {false, 0, 0};
#endif
}

PrefillChunkCheck blood_prefill_chunk_validate(int64_t n_tokens, int64_t pos, int64_t context) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, (uint64_t) n_tokens);
    wr_u64(in.data(), 16, (uint64_t) pos);
    wr_u64(in.data(), 24, (uint64_t) context);
    PrefillChunkCheck r{false, 0};
    if (!mf18_run(in, out, err)) return r;
    r.ok = rd_u64(out.data(), 0) != 0;
    r.error_code = (int) rd_u64(out.data(), 8);
    return r;
#else
    (void) n_tokens; (void) pos; (void) context; return {false, 0};
#endif
}

ForwardPartRowsCheck blood_forward_part_rows(int64_t T, int64_t l0, int64_t l1, int64_t n_layers) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(24, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, (uint64_t) T);
    wr_u64(in.data(), 16, (uint64_t) l0);
    wr_u64(in.data(), 24, (uint64_t) l1);
    wr_u64(in.data(), 32, (uint64_t) n_layers);
    ForwardPartRowsCheck r{0, 0, 0};
    if (!mf18_run(in, out, err)) return r;
    r.rows = (int64_t) rd_u64(out.data(), 0);
    r.layers = (int64_t) rd_u64(out.data(), 8);
    r.n_layers = (int64_t) rd_u64(out.data(), 16);
    return r;
#else
    (void) T; (void) l0; (void) l1; (void) n_layers; return {0, 0, 0};
#endif
}

PromptBufsAllocCheck blood_prompt_bufs_alloc(uint64_t R, uint64_t H, uint64_t alloc_granule) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, R);
    wr_u64(in.data(), 16, H);
    wr_u64(in.data(), 24, alloc_granule);
    PromptBufsAllocCheck r{0, 0};
    if (!mf18_run(in, out, err)) return r;
    r.bytes = rd_u64(out.data(), 0);
    r.count_only_bytes = rd_u64(out.data(), 8);
    return r;
#else
    (void) R; (void) H; (void) alloc_granule; return {0, 0};
#endif
}

DecodeWindowChunksCheck blood_decode_window_chunks(int64_t n_tokens, int64_t kMaxDecodeWindow) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, (uint64_t) n_tokens);
    wr_u64(in.data(), 16, (uint64_t) kMaxDecodeWindow);
    DecodeWindowChunksCheck r{0, 0};
    if (!mf18_run(in, out, err)) return r;
    r.n_chunks = (int64_t) rd_u64(out.data(), 0);
    r.last_chunk_rows = (int64_t) rd_u64(out.data(), 8);
    return r;
#else
    (void) n_tokens; (void) kMaxDecodeWindow; return {0, 0};
#endif
}

}  // namespace basalt::core::mf18
