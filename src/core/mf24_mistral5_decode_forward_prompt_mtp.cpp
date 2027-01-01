// src/core/mf24_mistral5_decode_forward_prompt_mtp.cpp - the MF24 Mistral5 actual continuation / prefill / decode /
// session_mtp host control Blood ABI bridge. Loads blood_m193.dll once, packs each decision's flat input the pure
// Blood mf24_mistral5_decode_forward_prompt_mtp export expects and hands the decision back. The stock mistral5
// session_decode.cpp (decode_window), session_forward.cpp (stage, forward), session_prompt.cpp (prefill_step) and
// session_mtp.cpp (mtp_history) consume it under BLOOD_MF24_MISTRAL5_DECODE_FORWARD_PROMPT_MTP=1; a missing DLL or a
// Blood error falls back to stock (safe).
#include "basalt/core/mf24_mistral5_decode_forward_prompt_mtp.hpp"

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

std::atomic<uint64_t> g_mf24_calls{0};
thread_local basalt::core::mf24::Mf24Status g_mf24_status = basalt::core::mf24::Mf24Status::Ok;

#ifdef _WIN32
typedef uint64_t (*Mf24Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
Mf24Fn g_mf24 = nullptr;
bool g_mf24_tried = false;
bool mf24_load(std::string& err) {
    if (g_mf24 != nullptr) return true;
    if (g_mf24_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_mf24_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_MF24_MISTRAL5_DECODE_FORWARD_PROMPT_MTP=1 but blood_m193.dll did not load"; return false; }
    g_mf24 = (Mf24Fn) GetProcAddress(h, "mf24_mistral5_decode_forward_prompt_mtp");
    if (g_mf24 == nullptr) { err = "blood_m193.dll is missing mf24_mistral5_decode_forward_prompt_mtp"; return false; }
    return true;
}
bool mf24_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    using basalt::core::mf24::Mf24Status;
    if (!mf24_load(err)) { g_mf24_status = Mf24Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_mf24(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_mf24_status = Mf24Status::Exc; err = "Blood mf24 dispatch threw"; return false;
    }
    if (rc == 0) {
        g_mf24_status = Mf24Status::Ok;
        g_mf24_calls.fetch_add(1, std::memory_order_relaxed);   // count only success (Ok).
        return true;
    }
    err.assign((char*) errbuf.data());
    if (rc == 2) {   // typed unsupported: stock fallback, NOT counted as success.
        if (err.empty()) err = "Blood mf24 typed unsupported";
        g_mf24_status = Mf24Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood mf24 plan failed";
    g_mf24_status = Mf24Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::mf24 {

bool blood_mf24_enabled() {
    const char* e = std::getenv("BLOOD_MF24_MISTRAL5_DECODE_FORWARD_PROMPT_MTP");
    return e != nullptr && std::string(e) == "1";
}
Mf24Status last_status() { return g_mf24_status; }
uint64_t call_count() { return g_mf24_calls.load(std::memory_order_relaxed); }

DecodeWindowValidateCheck blood_decode_window_validate(int64_t n_tokens, int64_t pos, bool stale, int64_t context,
                                                        int64_t cells_valid) {
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, (uint64_t) n_tokens);
    wr_u64(in.data(), 16, (uint64_t) pos);
    wr_u64(in.data(), 24, stale ? 1 : 0);
    wr_u64(in.data(), 32, (uint64_t) context);
    wr_u64(in.data(), 40, (uint64_t) cells_valid);
    DecodeWindowValidateCheck r{false, 0};
    if (!mf24_run(in, out, err)) return r;
    r.ok = rd_u64(out.data(), 0) != 0;
    r.error_code = (int) rd_u64(out.data(), 8);
    return r;
#else
    (void) n_tokens; (void) pos; (void) stale; (void) context; (void) cells_valid; return {false, 0};
#endif
}

DecodeWindowChunksCheck blood_decode_window_chunks(int64_t n_tokens, int64_t w_R) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, (uint64_t) n_tokens);
    wr_u64(in.data(), 16, (uint64_t) w_R);
    DecodeWindowChunksCheck r{0, 0};
    if (!mf24_run(in, out, err)) return r;
    r.n_chunks = (int64_t) rd_u64(out.data(), 0);
    r.last_chunk_rows = (int64_t) rd_u64(out.data(), 8);
    return r;
#else
    (void) n_tokens; (void) w_R; return {0, 0};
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
    if (!mf24_run(in, out, err)) return r;
    r.want = rd_u64(out.data(), 0) != 0;
    r.head = (int64_t) rd_u64(out.data(), 8);
    return r;
#else
    (void) n_tokens; (void) row_tokens; (void) last; (void) next_token; (void) logits; return {false, 0};
#endif
}

ForwardStageKeysCheck blood_forward_stage_keys(uint64_t rows, uint64_t R, bool adapted, uint64_t kStage) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, rows);
    wr_u64(in.data(), 16, R);
    wr_u64(in.data(), 24, adapted ? 1 : 0);
    wr_u64(in.data(), 32, kStage);
    ForwardStageKeysCheck r{0, 0};
    if (!mf24_run(in, out, err)) return r;
    r.io_bytes = rd_u64(out.data(), 0);
    r.stage_stride = rd_u64(out.data(), 8);
    return r;
#else
    (void) rows; (void) R; (void) adapted; (void) kStage; return {0, 0};
#endif
}

ForwardKeyCheck blood_forward_key(uint64_t keys, bool all_on_card, uint64_t head, uint64_t rows, bool vhead,
                                  bool adapted) {
#ifdef _WIN32
    std::vector<uint8_t> in(56, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, keys);
    wr_u64(in.data(), 16, all_on_card ? 1 : 0);
    wr_u64(in.data(), 24, head);
    wr_u64(in.data(), 32, rows);
    wr_u64(in.data(), 40, vhead ? 1 : 0);
    wr_u64(in.data(), 48, adapted ? 1 : 0);
    ForwardKeyCheck r{0};
    if (!mf24_run(in, out, err)) return r;
    r.key = rd_u64(out.data(), 0);
    return r;
#else
    (void) keys; (void) all_on_card; (void) head; (void) rows; (void) vhead; (void) adapted; return {0};
#endif
}

PrefillStepTailCheck blood_prefill_step_tail(int64_t rows, int64_t kRows, int64_t chunk_from) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, (uint64_t) rows);
    wr_u64(in.data(), 16, (uint64_t) kRows);
    wr_u64(in.data(), 24, (uint64_t) chunk_from);
    PrefillStepTailCheck r{false, 0};
    if (!mf24_run(in, out, err)) return r;
    r.tail = rd_u64(out.data(), 0) != 0;
    r.rows_used = (int64_t) rd_u64(out.data(), 8);
    return r;
#else
    (void) rows; (void) kRows; (void) chunk_from; return {false, 0};
#endif
}

MtpHistoryChunksCheck blood_mtp_history_chunks(int64_t rows, int64_t w_R) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 6);
    wr_u64(in.data(), 8, (uint64_t) rows);
    wr_u64(in.data(), 16, (uint64_t) w_R);
    MtpHistoryChunksCheck r{0, 0};
    if (!mf24_run(in, out, err)) return r;
    r.n_chunks = (int64_t) rd_u64(out.data(), 0);
    r.last_chunk_rows = (int64_t) rd_u64(out.data(), 8);
    return r;
#else
    (void) rows; (void) w_R; return {0, 0};
#endif
}

}  // namespace basalt::core::mf24
