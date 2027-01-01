// src/core/mf19_dense_decode_forward_prompt.cpp - the MF19 Qwen3.5 / Qwen3.8 dense true continuation / prefill /
// decode host control Blood ABI bridge. Loads blood_m193.dll once, packs each decision's flat input the pure Blood
// mf19_dense_decode_forward_prompt export expects and hands the decision back. The stock dense session_prompt.cpp
// (prefill_chunk, encode_image) and session_decode.cpp (decode_window tree / chunks) consume it under
// BLOOD_MF19_DENSE_DECODE_FORWARD_PROMPT=1; a missing DLL or a Blood error falls back to stock (safe).
#include "basalt/core/mf19_dense_decode_forward_prompt.hpp"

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

std::atomic<uint64_t> g_mf19_calls{0};
thread_local basalt::core::mf19::Mf19Status g_mf19_status = basalt::core::mf19::Mf19Status::Ok;

#ifdef _WIN32
typedef uint64_t (*Mf19Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
Mf19Fn g_mf19 = nullptr;
bool g_mf19_tried = false;
bool mf19_load(std::string& err) {
    if (g_mf19 != nullptr) return true;
    if (g_mf19_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_mf19_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_MF19_DENSE_DECODE_FORWARD_PROMPT=1 but blood_m193.dll did not load"; return false; }
    g_mf19 = (Mf19Fn) GetProcAddress(h, "mf19_dense_decode_forward_prompt");
    if (g_mf19 == nullptr) { err = "blood_m193.dll is missing mf19_dense_decode_forward_prompt"; return false; }
    return true;
}
bool mf19_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    using basalt::core::mf19::Mf19Status;
    if (!mf19_load(err)) { g_mf19_status = Mf19Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_mf19(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_mf19_status = Mf19Status::Exc; err = "Blood mf19 dispatch threw"; return false;
    }
    if (rc == 0) {
        g_mf19_status = Mf19Status::Ok;
        g_mf19_calls.fetch_add(1, std::memory_order_relaxed);   // count only success (Ok).
        return true;
    }
    err.assign((char*) errbuf.data());
    if (rc == 2) {   // typed unsupported: stock fallback, NOT counted as success.
        if (err.empty()) err = "Blood mf19 typed unsupported";
        g_mf19_status = Mf19Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood mf19 plan failed";
    g_mf19_status = Mf19Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::mf19 {

bool blood_mf19_enabled() {
    const char* e = std::getenv("BLOOD_MF19_DENSE_DECODE_FORWARD_PROMPT");
    return e != nullptr && std::string(e) == "1";
}
Mf19Status last_status() { return g_mf19_status; }
uint64_t call_count() { return g_mf19_calls.load(std::memory_order_relaxed); }

PrefillChunkCheck blood_prefill_chunk_validate(int64_t n_tokens, int64_t pos, int64_t max_context) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, (uint64_t) n_tokens);
    wr_u64(in.data(), 16, (uint64_t) pos);
    wr_u64(in.data(), 24, (uint64_t) max_context);
    PrefillChunkCheck r{false, 0};
    if (!mf19_run(in, out, err)) return r;
    r.ok = rd_u64(out.data(), 0) != 0;
    r.error_code = (int) rd_u64(out.data(), 8);
    return r;
#else
    (void) n_tokens; (void) pos; (void) max_context; return {false, 0};
#endif
}

DecodeWindowTreeCheck blood_decode_window_tree_validate(int64_t n_tokens, bool has_tree, bool tree_accepted, int64_t T,
                                                        int64_t h_dtree_n_nodes, bool tokens0_eq) {
#ifdef _WIN32
    std::vector<uint8_t> in(56, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, (uint64_t) n_tokens);
    wr_u64(in.data(), 16, has_tree ? 1 : 0);
    wr_u64(in.data(), 24, tree_accepted ? 1 : 0);
    wr_u64(in.data(), 32, (uint64_t) T);
    wr_u64(in.data(), 40, (uint64_t) h_dtree_n_nodes);
    wr_u64(in.data(), 48, tokens0_eq ? 1 : 0);
    DecodeWindowTreeCheck r{false, 0};
    if (!mf19_run(in, out, err)) return r;
    r.use_tree = rd_u64(out.data(), 0) != 0;
    r.n_tokens = (int64_t) rd_u64(out.data(), 8);
    return r;
#else
    (void) n_tokens; (void) has_tree; (void) tree_accepted; (void) T; (void) h_dtree_n_nodes; (void) tokens0_eq;
    return {false, 0};
#endif
}

DecodeWindowChunksCheck blood_decode_window_chunks(int64_t n_tokens, int64_t kWindow) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, (uint64_t) n_tokens);
    wr_u64(in.data(), 16, (uint64_t) kWindow);
    DecodeWindowChunksCheck r{0, 0};
    if (!mf19_run(in, out, err)) return r;
    r.n_chunks = (int64_t) rd_u64(out.data(), 0);
    r.last_chunk_rows = (int64_t) rd_u64(out.data(), 8);
    return r;
#else
    (void) n_tokens; (void) kWindow; return {0, 0};
#endif
}

PromptChunkGridCheck blood_prompt_chunk_grid(int64_t n_tokens, int64_t pos, int64_t chunk) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(24, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, (uint64_t) n_tokens);
    wr_u64(in.data(), 16, (uint64_t) pos);
    wr_u64(in.data(), 24, (uint64_t) chunk);
    PromptChunkGridCheck r{0, 0, 0};
    if (!mf19_run(in, out, err)) return r;
    r.n_chunks = (int64_t) rd_u64(out.data(), 0);
    r.last_chunk_rows = (int64_t) rd_u64(out.data(), 8);
    r.first_chunk_rows = (int64_t) rd_u64(out.data(), 16);
    return r;
#else
    (void) n_tokens; (void) pos; (void) chunk; return {0, 0, 0};
#endif
}

ForwardChunkRowsCheck blood_forward_chunk_rows(int64_t n_tokens, int64_t pos, int64_t chunk) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(24, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, (uint64_t) n_tokens);
    wr_u64(in.data(), 16, (uint64_t) pos);
    wr_u64(in.data(), 24, (uint64_t) chunk);
    ForwardChunkRowsCheck r{0, 0, 0};
    if (!mf19_run(in, out, err)) return r;
    r.rows = (int64_t) rd_u64(out.data(), 0);
    r.chunk_offset = (int64_t) rd_u64(out.data(), 8);
    r.pos3_size = rd_u64(out.data(), 16);
    return r;
#else
    (void) n_tokens; (void) pos; (void) chunk; return {0, 0, 0};
#endif
}

EncodeImageCheck blood_encode_image_validate(bool encoder_on, int64_t n_rows, int64_t n_embd) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(24, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, encoder_on ? 1 : 0);
    wr_u64(in.data(), 16, (uint64_t) n_rows);
    wr_u64(in.data(), 24, (uint64_t) n_embd);
    EncodeImageCheck r{false, 0, 0};
    if (!mf19_run(in, out, err)) return r;
    r.ok = rd_u64(out.data(), 0) != 0;
    r.error_code = (int) rd_u64(out.data(), 8);
    r.n_rows_out = (int64_t) rd_u64(out.data(), 16);
    return r;
#else
    (void) encoder_on; (void) n_rows; (void) n_embd; return {false, 0, 0};
#endif
}

}  // namespace basalt::core::mf19
