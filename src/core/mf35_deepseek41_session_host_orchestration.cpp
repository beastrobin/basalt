// src/core/mf35_deepseek41_session_host_orchestration.cpp - the MF35 DeepSeek41 session host orchestration Blood ABI bridge.
// Loads blood_m193.dll once, packs each mode's flat input the pure Blood mf35_deepseek41_session_host_orchestration export
// expects and hands the decision back. The stock deepseek41 session.cpp (session_rows_bytes, hand_off_out, hand_off_in,
// hand_off_rows, init, init_card, init_drafter, carry_feature_slots) consumes it under
// BLOOD_MF35_DEEPSEEK41_SESSION_HOST_ORCHESTRATION=1; a missing DLL or a Blood error falls back to stock (safe).
#include "basalt/core/mf35_deepseek41_session_host_orchestration.hpp"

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

std::atomic<uint64_t> g_mf35_calls{0};
thread_local basalt::core::mf35::Mf35Status g_mf35_status = basalt::core::mf35::Mf35Status::Ok;

#ifdef _WIN32
typedef uint64_t (*Mf35Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
Mf35Fn g_mf35 = nullptr;
bool g_mf35_tried = false;
bool mf35_load(std::string& err) {
    if (g_mf35 != nullptr) return true;
    if (g_mf35_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_mf35_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_MF35_DEEPSEEK41_SESSION_HOST_ORCHESTRATION=1 but blood_m193.dll did not load"; return false; }
    g_mf35 = (Mf35Fn) GetProcAddress(h, "mf35_deepseek41_session_host_orchestration");
    if (g_mf35 == nullptr) { err = "blood_m193.dll is missing mf35_deepseek41_session_host_orchestration"; return false; }
    return true;
}
bool mf35_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    using basalt::core::mf35::Mf35Status;
    if (!mf35_load(err)) { g_mf35_status = Mf35Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_mf35(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_mf35_status = Mf35Status::Exc; err = "Blood mf35 dispatch threw"; return false;
    }
    if (rc == 0) {
        g_mf35_status = Mf35Status::Ok;
        g_mf35_calls.fetch_add(1, std::memory_order_relaxed);   // count only success (Ok).
        return true;
    }
    err.assign((char*) errbuf.data());
    if (rc == 2) {   // typed unsupported: stock fallback, NOT counted as success.
        if (err.empty()) err = "Blood mf35 typed unsupported";
        g_mf35_status = Mf35Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood mf35 plan failed";
    g_mf35_status = Mf35Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::mf35 {

bool blood_mf35_enabled() {
    const char* e = std::getenv("BLOOD_MF35_DEEPSEEK41_SESSION_HOST_ORCHESTRATION");
    return e != nullptr && std::string(e) == "1";
}
Mf35Status last_status() { return g_mf35_status; }
uint64_t call_count() { return g_mf35_calls.load(std::memory_order_relaxed); }

uint64_t blood_session_rows_bytes(uint64_t card, uint64_t head_card, bool logits_only, bool draft, uint64_t n_vocab,
                                  uint64_t kMaxWindow, uint64_t dspark_feature_bytes) {
#ifdef _WIN32
    std::vector<uint8_t> in(64, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, card);
    wr_u64(in.data(), 16, head_card);
    wr_u64(in.data(), 24, logits_only ? 1 : 0);
    wr_u64(in.data(), 32, draft ? 1 : 0);
    wr_u64(in.data(), 40, n_vocab);
    wr_u64(in.data(), 48, kMaxWindow);
    wr_u64(in.data(), 56, dspark_feature_bytes);
    if (!mf35_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) card; (void) head_card; (void) logits_only; (void) draft; (void) n_vocab; (void) kMaxWindow;
    (void) dspark_feature_bytes; return 0;
#endif
}

HandOffBytesCheck blood_hand_off_bytes(uint64_t R, uint64_t kHcMult, uint64_t n_embd, uint64_t kHcCoef) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, R);
    wr_u64(in.data(), 16, kHcMult);
    wr_u64(in.data(), 24, n_embd);
    wr_u64(in.data(), 32, kHcCoef);
    HandOffBytesCheck r{0, 0};
    if (!mf35_run(in, out, err)) return r;
    r.xb = rd_u64(out.data(), 0);
    r.czb = rd_u64(out.data(), 8);
    return r;
#else
    (void) R; (void) kHcMult; (void) n_embd; (void) kHcCoef; return {0, 0};
#endif
}

uint64_t blood_hand_off_pf(uint64_t xcut) {
#ifdef _WIN32
    std::vector<uint8_t> in(16, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, xcut);
    if (!mf35_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) xcut; return 0;
#endif
}

InitCardSetupCheck blood_init_card_setup(uint64_t cards, uint64_t drafter_card) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(24, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, cards);
    wr_u64(in.data(), 16, drafter_card);
    InitCardSetupCheck r{0, 0, 0};
    if (!mf35_run(in, out, err)) return r;
    r.nc = rd_u64(out.data(), 0);
    r.split = rd_u64(out.data(), 8);
    r.drafter_card = rd_u64(out.data(), 16);
    return r;
#else
    (void) cards; (void) drafter_card; return {0, 0, 0};
#endif
}

InitCardGraphsCheck blood_init_card_graphs(bool adapters, uint64_t n_layers, uint64_t kMaxWindow) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, adapters ? 1 : 0);
    wr_u64(in.data(), 16, n_layers);
    wr_u64(in.data(), 24, kMaxWindow);
    InitCardGraphsCheck r{0, 0};
    if (!mf35_run(in, out, err)) return r;
    r.head_g = rd_u64(out.data(), 0);
    r.tail_g = rd_u64(out.data(), 8);
    return r;
#else
    (void) adapters; (void) n_layers; (void) kMaxWindow; return {0, 0};
#endif
}

uint64_t blood_init_drafter_card(bool split, uint64_t drafter_dev, uint64_t dev0, uint64_t dev1, uint64_t head_card) {
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, split ? 1 : 0);
    wr_u64(in.data(), 16, drafter_dev);
    wr_u64(in.data(), 24, dev0);
    wr_u64(in.data(), 32, dev1);
    wr_u64(in.data(), 40, head_card);
    if (!mf35_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) split; (void) drafter_dev; (void) dev0; (void) dev1; (void) head_card; return 0;
#endif
}

uint64_t blood_carry_feature_any(bool any_feat_on_src, uint64_t src_card) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 6);
    wr_u64(in.data(), 8, any_feat_on_src ? 1 : 0);
    wr_u64(in.data(), 16, src_card);
    if (!mf35_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) any_feat_on_src; (void) src_card; return 0;
#endif
}

}  // namespace basalt::core::mf35
