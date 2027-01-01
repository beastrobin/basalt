// src/core/mf38_deepseek41_session_step_host_lifecycle.cpp - the MF38 DeepSeek41 session_step.cpp host step scheduling /
// metadata lifecycle Blood ABI bridge. Loads blood_m193.dll once, packs each mode's flat input the pure Blood
// mf38_deepseek41_session_step_host_lifecycle export expects and hands the decision back. The stock deepseek41
// session_step.cpp (take_row0, step_prompt_tokens, step, sync_rewind, step_impl) consumes it under
// BLOOD_MF38_DEEPSEEK41_SESSION_STEP_HOST_LIFECYCLE=1; a missing DLL or a Blood error falls back to stock (safe).
#include "basalt/core/mf38_deepseek41_session_step_host_lifecycle.hpp"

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

std::atomic<uint64_t> g_mf38_calls{0};
thread_local basalt::core::mf38::Mf38Status g_mf38_status = basalt::core::mf38::Mf38Status::Ok;

#ifdef _WIN32
typedef uint64_t (*Mf38Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
Mf38Fn g_mf38 = nullptr;
bool g_mf38_tried = false;
bool mf38_load(std::string& err) {
    if (g_mf38 != nullptr) return true;
    if (g_mf38_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_mf38_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_MF38_DEEPSEEK41_SESSION_STEP_HOST_LIFECYCLE=1 but blood_m193.dll did not load"; return false; }
    g_mf38 = (Mf38Fn) GetProcAddress(h, "mf38_deepseek41_session_step_host_lifecycle");
    if (g_mf38 == nullptr) { err = "blood_m193.dll is missing mf38_deepseek41_session_step_host_lifecycle"; return false; }
    return true;
}
bool mf38_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    using basalt::core::mf38::Mf38Status;
    if (!mf38_load(err)) { g_mf38_status = Mf38Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_mf38(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_mf38_status = Mf38Status::Exc; err = "Blood mf38 dispatch threw"; return false;
    }
    if (rc == 0) {
        g_mf38_status = Mf38Status::Ok;
        g_mf38_calls.fetch_add(1, std::memory_order_relaxed);   // count only success (Ok).
        return true;
    }
    err.assign((char*) errbuf.data());
    if (rc == 2) {   // typed unsupported: stock fallback, NOT counted as success.
        if (err.empty()) err = "Blood mf38 typed unsupported";
        g_mf38_status = Mf38Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood mf38 plan failed";
    g_mf38_status = Mf38Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::mf38 {

bool blood_mf38_enabled() {
    const char* e = std::getenv("BLOOD_MF38_DEEPSEEK41_SESSION_STEP_HOST_LIFECYCLE");
    return e != nullptr && std::string(e) == "1";
}
Mf38Status last_status() { return g_mf38_status; }
uint64_t call_count() { return g_mf38_calls.load(std::memory_order_relaxed); }

uint64_t blood_take_row0_reuse_validate(uint64_t row0_, uint64_t token, uint64_t row0_token_, uint64_t pos,
                                        uint64_t row0_pos_, uint64_t prev_match) {
#ifdef _WIN32
    std::vector<uint8_t> in(56, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, row0_);
    wr_u64(in.data(), 16, token);
    wr_u64(in.data(), 24, row0_token_);
    wr_u64(in.data(), 32, pos);
    wr_u64(in.data(), 40, row0_pos_);
    wr_u64(in.data(), 48, prev_match);
    if (!mf38_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) row0_; (void) token; (void) row0_token_; (void) pos; (void) row0_pos_; (void) prev_match; return 0;
#endif
}

uint64_t blood_step_prompt_tokens_can_win(uint64_t dump_empty, uint64_t op0, uint64_t op0_graph_capable, uint64_t split_,
                                          uint64_t op_head_, uint64_t op_head_graph_capable) {
#ifdef _WIN32
    std::vector<uint8_t> in(56, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, dump_empty);
    wr_u64(in.data(), 16, op0);
    wr_u64(in.data(), 24, op0_graph_capable);
    wr_u64(in.data(), 32, split_);
    wr_u64(in.data(), 40, op_head_);
    wr_u64(in.data(), 48, op_head_graph_capable);
    if (!mf38_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) dump_empty; (void) op0; (void) op0_graph_capable; (void) split_; (void) op_head_; (void) op_head_graph_capable;
    return 0;
#endif
}

uint64_t blood_step_prompt_tokens_wmax(uint64_t can_win, uint64_t kMaxWindow) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, can_win);
    wr_u64(in.data(), 16, kMaxWindow);
    if (!mf38_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) can_win; (void) kMaxWindow; return 0;
#endif
}

uint64_t blood_step_kv_valid(uint64_t kv_valid_, uint64_t pos) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, kv_valid_);
    wr_u64(in.data(), 16, pos);
    if (!mf38_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) kv_valid_; (void) pos; return 0;
#endif
}

uint64_t blood_sync_rewind_reset(uint64_t pos) {
#ifdef _WIN32
    std::vector<uint8_t> in(16, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, pos);
    if (!mf38_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) pos; return 0;
#endif
}

uint64_t blood_sync_rewind_resize(uint64_t pos, uint64_t hist_size) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, pos);
    wr_u64(in.data(), 16, hist_size);
    if (!mf38_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) pos; (void) hist_size; return 0;
#endif
}

uint64_t blood_step_impl_from(uint64_t take_row0_result) {
#ifdef _WIN32
    std::vector<uint8_t> in(16, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 6);
    wr_u64(in.data(), 8, take_row0_result);
    if (!mf38_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) take_row0_result; return 0;
#endif
}

}  // namespace basalt::core::mf38
