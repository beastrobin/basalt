// src/core/mf23_gemma4_decode_forward_prompt.cpp - the MF23 Gemma4 true continuation / prefill / decode host control
// Blood ABI bridge. Loads blood_m193.dll once, packs each decision's flat input the pure Blood
// mf23_gemma4_decode_forward_prompt export expects and hands the decision back. The stock gemma4 session_decode.cpp
// (decode_window), session_forward.cpp (stage, launch_window, forward) and session_prompt.cpp (prefill_chunk) consume
// it under BLOOD_MF23_GEMMA4_DECODE_FORWARD_PROMPT=1; a missing DLL or a Blood error falls back to stock (safe).
#include "basalt/core/mf23_gemma4_decode_forward_prompt.hpp"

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

std::atomic<uint64_t> g_mf23_calls{0};
thread_local basalt::core::mf23::Mf23Status g_mf23_status = basalt::core::mf23::Mf23Status::Ok;

#ifdef _WIN32
typedef uint64_t (*Mf23Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
Mf23Fn g_mf23 = nullptr;
bool g_mf23_tried = false;
bool mf23_load(std::string& err) {
    if (g_mf23 != nullptr) return true;
    if (g_mf23_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_mf23_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_MF23_GEMMA4_DECODE_FORWARD_PROMPT=1 but blood_m193.dll did not load"; return false; }
    g_mf23 = (Mf23Fn) GetProcAddress(h, "mf23_gemma4_decode_forward_prompt");
    if (g_mf23 == nullptr) { err = "blood_m193.dll is missing mf23_gemma4_decode_forward_prompt"; return false; }
    return true;
}
bool mf23_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    using basalt::core::mf23::Mf23Status;
    if (!mf23_load(err)) { g_mf23_status = Mf23Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_mf23(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_mf23_status = Mf23Status::Exc; err = "Blood mf23 dispatch threw"; return false;
    }
    if (rc == 0) {
        g_mf23_status = Mf23Status::Ok;
        g_mf23_calls.fetch_add(1, std::memory_order_relaxed);   // count only success (Ok).
        return true;
    }
    err.assign((char*) errbuf.data());
    if (rc == 2) {   // typed unsupported: stock fallback, NOT counted as success.
        if (err.empty()) err = "Blood mf23 typed unsupported";
        g_mf23_status = Mf23Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood mf23 plan failed";
    g_mf23_status = Mf23Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::mf23 {

bool blood_mf23_enabled() {
    const char* e = std::getenv("BLOOD_MF23_GEMMA4_DECODE_FORWARD_PROMPT");
    return e != nullptr && std::string(e) == "1";
}
Mf23Status last_status() { return g_mf23_status; }
uint64_t call_count() { return g_mf23_calls.load(std::memory_order_relaxed); }

DecodeWindowValidateExtCheck blood_decode_window_validate_ext(int64_t n_tokens, int64_t pos, int64_t cells_valid,
                                                              bool stale, int64_t context) {
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, (uint64_t) n_tokens);
    wr_u64(in.data(), 16, (uint64_t) pos);
    wr_u64(in.data(), 24, (uint64_t) cells_valid);
    wr_u64(in.data(), 32, stale ? 1 : 0);
    wr_u64(in.data(), 40, (uint64_t) context);
    DecodeWindowValidateExtCheck r{false, 0};
    if (!mf23_run(in, out, err)) return r;
    r.ok = rd_u64(out.data(), 0) != 0;
    r.error_code = (int) rd_u64(out.data(), 8);
    return r;
#else
    (void) n_tokens; (void) pos; (void) cells_valid; (void) stale; (void) context; return {false, 0};
#endif
}

DecodeWindowChunksCheck blood_decode_window_chunks(int64_t n_tokens, int64_t kRows) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, (uint64_t) n_tokens);
    wr_u64(in.data(), 16, (uint64_t) kRows);
    DecodeWindowChunksCheck r{0, 0};
    if (!mf23_run(in, out, err)) return r;
    r.n_chunks = (int64_t) rd_u64(out.data(), 0);
    r.last_chunk_rows = (int64_t) rd_u64(out.data(), 8);
    return r;
#else
    (void) n_tokens; (void) kRows; return {0, 0};
#endif
}

DecodeWindowHeadCheck blood_decode_window_head(int64_t n_tokens, bool row_tokens, bool last, bool next_token,
                                               bool logits) {
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, (uint64_t) n_tokens);
    wr_u64(in.data(), 16, row_tokens ? 1 : 0);
    wr_u64(in.data(), 24, last ? 1 : 0);
    wr_u64(in.data(), 32, next_token ? 1 : 0);
    wr_u64(in.data(), 40, logits ? 1 : 0);
    DecodeWindowHeadCheck r{false, 0};
    if (!mf23_run(in, out, err)) return r;
    r.want = rd_u64(out.data(), 0) != 0;
    r.head = (int64_t) rd_u64(out.data(), 8);
    return r;
#else
    (void) n_tokens; (void) row_tokens; (void) last; (void) next_token; (void) logits; return {false, 0};
#endif
}

ForwardStageKeysCheck blood_forward_stage_keys(uint64_t rows, uint64_t R, uint64_t n_used, uint64_t n_layers) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(24, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, rows);
    wr_u64(in.data(), 16, R);
    wr_u64(in.data(), 24, n_used);
    wr_u64(in.data(), 32, n_layers);
    ForwardStageKeysCheck r{0, 0, 0};
    if (!mf23_run(in, out, err)) return r;
    r.io_bytes = rd_u64(out.data(), 0);
    r.lookups = rd_u64(out.data(), 8);
    r.keys = rd_u64(out.data(), 16);
    return r;
#else
    (void) rows; (void) R; (void) n_used; (void) n_layers; return {0, 0, 0};
#endif
}

ForwardKeyCheck blood_forward_key(uint64_t keys, uint64_t head, uint64_t rows) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, keys);
    wr_u64(in.data(), 16, head);
    wr_u64(in.data(), 24, rows);
    ForwardKeyCheck r{0};
    if (!mf23_run(in, out, err)) return r;
    r.key = rd_u64(out.data(), 0);
    return r;
#else
    (void) keys; (void) head; (void) rows; return {0};
#endif
}

PrefillChunkValidateCheck blood_prefill_chunk_validate(int64_t n_tokens, int64_t pos, int64_t cells_valid, bool stale,
                                                        int64_t context) {
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, (uint64_t) n_tokens);
    wr_u64(in.data(), 16, (uint64_t) pos);
    wr_u64(in.data(), 24, (uint64_t) cells_valid);
    wr_u64(in.data(), 32, stale ? 1 : 0);
    wr_u64(in.data(), 40, (uint64_t) context);
    PrefillChunkValidateCheck r{false, 0};
    if (!mf23_run(in, out, err)) return r;
    r.ok = rd_u64(out.data(), 0) != 0;
    r.error_code = (int) rd_u64(out.data(), 8);
    return r;
#else
    (void) n_tokens; (void) pos; (void) cells_valid; (void) stale; (void) context; return {false, 0};
#endif
}

PrefillChunkGridCheck blood_prefill_chunk_grid(int64_t n_tokens, int64_t pos, int64_t kChunk) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(24, 0);
    std::string err;
    wr_u64(in.data(), 0, 6);
    wr_u64(in.data(), 8, (uint64_t) n_tokens);
    wr_u64(in.data(), 16, (uint64_t) pos);
    wr_u64(in.data(), 24, (uint64_t) kChunk);
    PrefillChunkGridCheck r{0, 0, 0};
    if (!mf23_run(in, out, err)) return r;
    r.n_chunks = (int64_t) rd_u64(out.data(), 0);
    r.last_chunk_rows = (int64_t) rd_u64(out.data(), 8);
    r.first_chunk_rows = (int64_t) rd_u64(out.data(), 16);
    return r;
#else
    (void) n_tokens; (void) pos; (void) kChunk; return {0, 0, 0};
#endif
}

}  // namespace basalt::core::mf23
