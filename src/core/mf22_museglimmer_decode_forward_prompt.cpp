// src/core/mf22_museglimmer_decode_forward_prompt.cpp - the MF22 MuseGlimmer true text continuation / prefill / decode
// host control Blood ABI bridge. Loads blood_m193.dll once, packs each decision's flat input the pure Blood
// mf22_museglimmer_decode_forward_prompt export expects and hands the decision back. The stock museglimmer
// session_decode.cpp (decode_window), session_forward.cpp (stage, forward) and session_prompt.cpp (prefill_chunk)
// consume it under BLOOD_MF22_MUSEGLIMMER_DECODE_FORWARD_PROMPT=1; a missing DLL or a Blood error falls back to stock
// (safe).
#include "basalt/core/mf22_museglimmer_decode_forward_prompt.hpp"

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

std::atomic<uint64_t> g_mf22_calls{0};
thread_local basalt::core::mf22::Mf22Status g_mf22_status = basalt::core::mf22::Mf22Status::Ok;

#ifdef _WIN32
typedef uint64_t (*Mf22Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
Mf22Fn g_mf22 = nullptr;
bool g_mf22_tried = false;
bool mf22_load(std::string& err) {
    if (g_mf22 != nullptr) return true;
    if (g_mf22_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_mf22_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_MF22_MUSEGLIMMER_DECODE_FORWARD_PROMPT=1 but blood_m193.dll did not load"; return false; }
    g_mf22 = (Mf22Fn) GetProcAddress(h, "mf22_museglimmer_decode_forward_prompt");
    if (g_mf22 == nullptr) { err = "blood_m193.dll is missing mf22_museglimmer_decode_forward_prompt"; return false; }
    return true;
}
bool mf22_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    using basalt::core::mf22::Mf22Status;
    if (!mf22_load(err)) { g_mf22_status = Mf22Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_mf22(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_mf22_status = Mf22Status::Exc; err = "Blood mf22 dispatch threw"; return false;
    }
    if (rc == 0) {
        g_mf22_status = Mf22Status::Ok;
        g_mf22_calls.fetch_add(1, std::memory_order_relaxed);   // count only success (Ok).
        return true;
    }
    err.assign((char*) errbuf.data());
    if (rc == 2) {   // typed unsupported: stock fallback, NOT counted as success.
        if (err.empty()) err = "Blood mf22 typed unsupported";
        g_mf22_status = Mf22Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood mf22 plan failed";
    g_mf22_status = Mf22Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::mf22 {

bool blood_mf22_enabled() {
    const char* e = std::getenv("BLOOD_MF22_MUSEGLIMMER_DECODE_FORWARD_PROMPT");
    return e != nullptr && std::string(e) == "1";
}
Mf22Status last_status() { return g_mf22_status; }
uint64_t call_count() { return g_mf22_calls.load(std::memory_order_relaxed); }

DecodeWindowValidateCheck blood_decode_window_validate(int64_t n_tokens, int64_t pos, bool stale, int64_t context,
                                                        int64_t kv_valid) {
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, (uint64_t) n_tokens);
    wr_u64(in.data(), 16, (uint64_t) pos);
    wr_u64(in.data(), 24, stale ? 1 : 0);
    wr_u64(in.data(), 32, (uint64_t) context);
    wr_u64(in.data(), 40, (uint64_t) kv_valid);
    DecodeWindowValidateCheck r{false, 0};
    if (!mf22_run(in, out, err)) return r;
    r.ok = rd_u64(out.data(), 0) != 0;
    r.error_code = (int) rd_u64(out.data(), 8);
    return r;
#else
    (void) n_tokens; (void) pos; (void) stale; (void) context; (void) kv_valid; return {false, 0};
#endif
}

DecodeWindowChunksCheck blood_decode_window_chunks(int64_t n_tokens, int64_t cap) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, (uint64_t) n_tokens);
    wr_u64(in.data(), 16, (uint64_t) cap);
    DecodeWindowChunksCheck r{0, 0};
    if (!mf22_run(in, out, err)) return r;
    r.n_chunks = (int64_t) rd_u64(out.data(), 0);
    r.last_chunk_rows = (int64_t) rd_u64(out.data(), 8);
    return r;
#else
    (void) n_tokens; (void) cap; return {0, 0};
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
    if (!mf22_run(in, out, err)) return r;
    r.want = rd_u64(out.data(), 0) != 0;
    r.head = (int64_t) rd_u64(out.data(), 8);
    return r;
#else
    (void) n_tokens; (void) row_tokens; (void) last; (void) next_token; (void) logits; return {false, 0};
#endif
}

ForwardStageRowsCheck blood_forward_stage_rows(uint64_t rows, uint64_t R, bool adapted, uint64_t kStage) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, rows);
    wr_u64(in.data(), 16, R);
    wr_u64(in.data(), 24, adapted ? 1 : 0);
    wr_u64(in.data(), 32, kStage);
    ForwardStageRowsCheck r{0, 0};
    if (!mf22_run(in, out, err)) return r;
    r.io_bytes = rd_u64(out.data(), 0);
    r.stage_stride = rd_u64(out.data(), 8);
    return r;
#else
    (void) rows; (void) R; (void) adapted; (void) kStage; return {0, 0};
#endif
}

ForwardKeyCheck blood_forward_key(uint64_t head, uint64_t rows, bool tree, uint64_t dma_prefix, bool adapted) {
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, head);
    wr_u64(in.data(), 16, rows);
    wr_u64(in.data(), 24, tree ? 1 : 0);
    wr_u64(in.data(), 32, dma_prefix);
    wr_u64(in.data(), 40, adapted ? 1 : 0);
    ForwardKeyCheck r{0, 0};
    if (!mf22_run(in, out, err)) return r;
    r.key = rd_u64(out.data(), 0);
    r.dma_prefix = rd_u64(out.data(), 8);
    return r;
#else
    (void) head; (void) rows; (void) tree; (void) dma_prefix; (void) adapted; return {0, 0};
#endif
}

PrefillChunkValidateCheck blood_prefill_chunk_validate(int64_t n_tokens, int64_t pos, bool stale, int64_t context) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, (uint64_t) n_tokens);
    wr_u64(in.data(), 16, (uint64_t) pos);
    wr_u64(in.data(), 24, stale ? 1 : 0);
    wr_u64(in.data(), 32, (uint64_t) context);
    PrefillChunkValidateCheck r{false, 0};
    if (!mf22_run(in, out, err)) return r;
    r.ok = rd_u64(out.data(), 0) != 0;
    r.error_code = (int) rd_u64(out.data(), 8);
    return r;
#else
    (void) n_tokens; (void) pos; (void) stale; (void) context; return {false, 0};
#endif
}

}  // namespace basalt::core::mf22
