// src/core/mf34_museglimmer_session_host_control.cpp - the MF34 Muse Glimmer session host control Blood ABI bridge. Loads
// blood_m193.dll once, packs each mode's flat input the pure Blood mf34_museglimmer_session_host_control export expects and
// hands the decision back. The stock museglimmer session.cpp (lay_shared, lay_own, attach_bytes, Shared::init,
// Session::init) consumes it under BLOOD_MF34_MUSEGLIMMER_SESSION_HOST_CONTROL=1; a missing DLL or a Blood error falls
// back to stock (safe).
#include "basalt/core/mf34_museglimmer_session_host_control.hpp"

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

std::atomic<uint64_t> g_mf34_calls{0};
thread_local basalt::core::mf34::Mf34Status g_mf34_status = basalt::core::mf34::Mf34Status::Ok;

#ifdef _WIN32
typedef uint64_t (*Mf34Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
Mf34Fn g_mf34 = nullptr;
bool g_mf34_tried = false;
bool mf34_load(std::string& err) {
    if (g_mf34 != nullptr) return true;
    if (g_mf34_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_mf34_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_MF34_MUSEGLIMMER_SESSION_HOST_CONTROL=1 but blood_m193.dll did not load"; return false; }
    g_mf34 = (Mf34Fn) GetProcAddress(h, "mf34_museglimmer_session_host_control");
    if (g_mf34 == nullptr) { err = "blood_m193.dll is missing mf34_museglimmer_session_host_control"; return false; }
    return true;
}
bool mf34_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    using basalt::core::mf34::Mf34Status;
    if (!mf34_load(err)) { g_mf34_status = Mf34Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_mf34(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_mf34_status = Mf34Status::Exc; err = "Blood mf34 dispatch threw"; return false;
    }
    if (rc == 0) {
        g_mf34_status = Mf34Status::Ok;
        g_mf34_calls.fetch_add(1, std::memory_order_relaxed);   // count only success (Ok).
        return true;
    }
    err.assign((char*) errbuf.data());
    if (rc == 2) {   // typed unsupported: stock fallback, NOT counted as success.
        if (err.empty()) err = "Blood mf34 typed unsupported";
        g_mf34_status = Mf34Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood mf34 plan failed";
    g_mf34_status = Mf34Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::mf34 {

bool blood_mf34_enabled() {
    const char* e = std::getenv("BLOOD_MF34_MUSEGLIMMER_SESSION_HOST_CONTROL");
    return e != nullptr && std::string(e) == "1";
}
Mf34Status last_status() { return g_mf34_status; }
uint64_t call_count() { return g_mf34_calls.load(std::memory_order_relaxed); }

uint64_t blood_lay_shared_QG(uint64_t n_head, uint64_t hd, uint64_t n_kv) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, n_head);
    wr_u64(in.data(), 16, hd);
    wr_u64(in.data(), 24, n_kv);
    if (!mf34_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) n_head; (void) hd; (void) n_kv; return 0;
#endif
}

uint64_t blood_lay_shared_reuse(bool text_split, uint64_t sessions, uint64_t R, uint64_t kRows, uint64_t vocab_rows,
                                uint64_t kChunk, uint64_t E) {
#ifdef _WIN32
    std::vector<uint8_t> in(64, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, text_split ? 1 : 0);
    wr_u64(in.data(), 16, sessions);
    wr_u64(in.data(), 24, R);
    wr_u64(in.data(), 32, kRows);
    wr_u64(in.data(), 40, vocab_rows);
    wr_u64(in.data(), 48, kChunk);
    wr_u64(in.data(), 56, E);
    if (!mf34_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) text_split; (void) sessions; (void) R; (void) kRows; (void) vocab_rows; (void) kChunk; (void) E; return 0;
#endif
}

uint64_t blood_lay_shared_B(bool main, bool blog, uint64_t R, uint64_t kRows) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, main ? 1 : 0);
    wr_u64(in.data(), 16, blog ? 1 : 0);
    wr_u64(in.data(), 24, R);
    wr_u64(in.data(), 32, kRows);
    if (!mf34_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) main; (void) blog; (void) R; (void) kRows; return 0;
#endif
}

uint64_t blood_lay_own_lp_bytes(uint64_t rows, uint64_t n_vocab) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, rows);
    wr_u64(in.data(), 16, n_vocab);
    if (!mf34_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) rows; (void) n_vocab; return 0;
#endif
}

uint64_t blood_attach_slots(int64_t kv_stage_slots, bool kv_host_vmm, uint64_t sessions) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, (uint64_t) kv_stage_slots);
    wr_u64(in.data(), 16, kv_host_vmm ? 1 : 0);
    wr_u64(in.data(), 24, sessions);
    if (!mf34_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) kv_stage_slots; (void) kv_host_vmm; (void) sessions; return 0;
#endif
}

SharedInitAliasCheck blood_shared_init_alias(bool main, bool kv_alias_prompt, uint64_t n_slots) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, main ? 1 : 0);
    wr_u64(in.data(), 16, kv_alias_prompt ? 1 : 0);
    wr_u64(in.data(), 24, n_slots);
    SharedInitAliasCheck r{false, 0};
    if (!mf34_run(in, out, err)) return r;
    r.alias = rd_u64(out.data(), 0) != 0;
    r.alloc_slots = rd_u64(out.data(), 8);
    return r;
#else
    (void) main; (void) kv_alias_prompt; (void) n_slots; return {false, 0};
#endif
}

uint64_t blood_session_init_pipe_ev(uint64_t cards, bool device_neq, uint64_t sessions) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 6);
    wr_u64(in.data(), 8, cards);
    wr_u64(in.data(), 16, device_neq ? 1 : 0);
    wr_u64(in.data(), 24, sessions);
    if (!mf34_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) cards; (void) device_neq; (void) sessions; return 0;
#endif
}

}  // namespace basalt::core::mf34
