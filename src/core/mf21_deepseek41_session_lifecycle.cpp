// src/core/mf21_deepseek41_session_lifecycle.cpp - the MF21 DeepSeek V4.1 actual session lifecycle Blood ABI bridge.
// Loads blood_m193.dll once, packs each decision's flat input the pure Blood mf21_deepseek41_session_lifecycle export
// expects and hands the decision back. The stock deepseek41 session_state.cpp (running_state, running_restored,
// save_profile), session_decode.cpp (draft_begin, draft_batch) and session_prompt.cpp (prefill_chunk) consume it under
// BLOOD_MF21_DEEPSEEK41_SESSION_LIFECYCLE=1; a missing DLL or a Blood error falls back to stock (safe).
#include "basalt/core/mf21_deepseek41_session_lifecycle.hpp"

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

std::atomic<uint64_t> g_mf21_calls{0};
thread_local basalt::core::mf21::Mf21Status g_mf21_status = basalt::core::mf21::Mf21Status::Ok;

#ifdef _WIN32
typedef uint64_t (*Mf21Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
Mf21Fn g_mf21 = nullptr;
bool g_mf21_tried = false;
bool mf21_load(std::string& err) {
    if (g_mf21 != nullptr) return true;
    if (g_mf21_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_mf21_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_MF21_DEEPSEEK41_SESSION_LIFECYCLE=1 but blood_m193.dll did not load"; return false; }
    g_mf21 = (Mf21Fn) GetProcAddress(h, "mf21_deepseek41_session_lifecycle");
    if (g_mf21 == nullptr) { err = "blood_m193.dll is missing mf21_deepseek41_session_lifecycle"; return false; }
    return true;
}
bool mf21_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    using basalt::core::mf21::Mf21Status;
    if (!mf21_load(err)) { g_mf21_status = Mf21Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_mf21(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_mf21_status = Mf21Status::Exc; err = "Blood mf21 dispatch threw"; return false;
    }
    if (rc == 0) {
        g_mf21_status = Mf21Status::Ok;
        g_mf21_calls.fetch_add(1, std::memory_order_relaxed);   // count only success (Ok).
        return true;
    }
    err.assign((char*) errbuf.data());
    if (rc == 2) {   // typed unsupported: stock fallback, NOT counted as success.
        if (err.empty()) err = "Blood mf21 typed unsupported";
        g_mf21_status = Mf21Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood mf21 plan failed";
    g_mf21_status = Mf21Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::mf21 {

bool blood_mf21_enabled() {
    const char* e = std::getenv("BLOOD_MF21_DEEPSEEK41_SESSION_LIFECYCLE");
    return e != nullptr && std::string(e) == "1";
}
Mf21Status last_status() { return g_mf21_status; }
uint64_t call_count() { return g_mf21_calls.load(std::memory_order_relaxed); }

RunningStateCheck blood_running_state_validate(bool ops_on, int64_t pos, bool save, int64_t whole_from) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, ops_on ? 1 : 0);
    wr_u64(in.data(), 16, (uint64_t) pos);
    wr_u64(in.data(), 24, save ? 1 : 0);
    wr_u64(in.data(), 32, (uint64_t) whole_from);
    RunningStateCheck r{false, 0};
    if (!mf21_run(in, out, err)) return r;
    r.ok = rd_u64(out.data(), 0) != 0;
    r.error_code = (int) rd_u64(out.data(), 8);
    return r;
#else
    (void) ops_on; (void) pos; (void) save; (void) whole_from; return {false, 0};
#endif
}

RunningRestoredCheck blood_running_restored_validate(bool ops_on, int64_t pos, int64_t kv_valid) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, ops_on ? 1 : 0);
    wr_u64(in.data(), 16, (uint64_t) pos);
    wr_u64(in.data(), 24, (uint64_t) kv_valid);
    RunningRestoredCheck r{false, 0};
    if (!mf21_run(in, out, err)) return r;
    r.ok = rd_u64(out.data(), 0) != 0;
    r.error_code = (int) rd_u64(out.data(), 8);
    return r;
#else
    (void) ops_on; (void) pos; (void) kv_valid; return {false, 0};
#endif
}

DraftBeginCheck blood_draft_begin_validate(bool drafter_on, int64_t max_window, int64_t kDsparkBlock, int64_t n) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(24, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, drafter_on ? 1 : 0);
    wr_u64(in.data(), 16, (uint64_t) max_window);
    wr_u64(in.data(), 24, (uint64_t) kDsparkBlock);
    wr_u64(in.data(), 32, (uint64_t) n);
    DraftBeginCheck r{false, 0, 0};
    if (!mf21_run(in, out, err)) return r;
    r.ok = rd_u64(out.data(), 0) != 0;
    r.error_code = (int) rd_u64(out.data(), 8);
    r.cap = (int64_t) rd_u64(out.data(), 16);
    return r;
#else
    (void) drafter_on; (void) max_window; (void) kDsparkBlock; (void) n; return {false, 0, 0};
#endif
}

DraftBatchCheck blood_draft_batch_validate(int64_t count, int64_t same_model_count, int64_t drafters_loaded_count) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, (uint64_t) count);
    wr_u64(in.data(), 16, (uint64_t) same_model_count);
    wr_u64(in.data(), 24, (uint64_t) drafters_loaded_count);
    DraftBatchCheck r{false, 0};
    if (!mf21_run(in, out, err)) return r;
    r.ok = rd_u64(out.data(), 0) != 0;
    r.error_code = (int) rd_u64(out.data(), 8);
    return r;
#else
    (void) count; (void) same_model_count; (void) drafters_loaded_count; return {false, 0};
#endif
}

PrefillChunkCheck blood_prefill_chunk_validate(int64_t pos, int64_t n_tokens, int64_t rows_after, int64_t kv_valid,
                                               int64_t context) {
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, (uint64_t) pos);
    wr_u64(in.data(), 16, (uint64_t) n_tokens);
    wr_u64(in.data(), 24, (uint64_t) rows_after);
    wr_u64(in.data(), 32, (uint64_t) kv_valid);
    wr_u64(in.data(), 40, (uint64_t) context);
    PrefillChunkCheck r{false, 0};
    if (!mf21_run(in, out, err)) return r;
    r.ok = rd_u64(out.data(), 0) != 0;
    r.error_code = (int) rd_u64(out.data(), 8);
    return r;
#else
    (void) pos; (void) n_tokens; (void) rows_after; (void) kv_valid; (void) context; return {false, 0};
#endif
}

SaveProfileCheck blood_save_profile_validate(int64_t lookups, int64_t saved_lookups, int64_t n_layers,
                                             int64_t n_expert, int64_t pairs_size) {
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, (uint64_t) lookups);
    wr_u64(in.data(), 16, (uint64_t) saved_lookups);
    wr_u64(in.data(), 24, (uint64_t) n_layers);
    wr_u64(in.data(), 32, (uint64_t) n_expert);
    wr_u64(in.data(), 40, (uint64_t) pairs_size);
    SaveProfileCheck r{false, 0};
    if (!mf21_run(in, out, err)) return r;
    r.ok = rd_u64(out.data(), 0) != 0;
    r.error_code = (int) rd_u64(out.data(), 8);
    return r;
#else
    (void) lookups; (void) saved_lookups; (void) n_layers; (void) n_expert; (void) pairs_size; return {false, 0};
#endif
}

}  // namespace basalt::core::mf21
