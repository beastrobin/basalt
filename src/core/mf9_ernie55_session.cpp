// src/core/mf9_ernie55_session.cpp - the MF9 ERNIE-5.5 session cache / context planning Blood ABI bridge. Loads
// blood_m193.dll once, packs each decision's flat input the pure Blood mf9_ernie55_session export expects and hands
// the decision back. The stock ernie55 context_policy.hpp (dsa_bytes_per_position, bytes_per_position,
// dsa_base_positions, startup_positions, startup_kv_bytes, plan_context) + session.cpp consume it under
// BLOOD_MF9_ERNIE55_SESSION=1; a missing DLL or a Blood error falls back to stock (safe).
#include "basalt/core/mf9_ernie55_session.hpp"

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

std::atomic<uint64_t> g_mf9_calls{0};
thread_local basalt::core::mf9::Mf9Status g_mf9_status = basalt::core::mf9::Mf9Status::Ok;

#ifdef _WIN32
typedef uint64_t (*Mf9Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
Mf9Fn g_mf9 = nullptr;
bool g_mf9_tried = false;
bool mf9_load(std::string& err) {
    if (g_mf9 != nullptr) return true;
    if (g_mf9_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_mf9_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_MF9_ERNIE55_SESSION=1 but blood_m193.dll did not load"; return false; }
    g_mf9 = (Mf9Fn) GetProcAddress(h, "mf9_ernie55_session");
    if (g_mf9 == nullptr) { err = "blood_m193.dll is missing mf9_ernie55_session"; return false; }
    return true;
}
bool mf9_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    using basalt::core::mf9::Mf9Status;
    if (!mf9_load(err)) { g_mf9_status = Mf9Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_mf9(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_mf9_status = Mf9Status::Exc; err = "Blood mf9 dispatch threw"; return false;
    }
    if (rc == 0) {
        g_mf9_status = Mf9Status::Ok;
        g_mf9_calls.fetch_add(1, std::memory_order_relaxed);   // count only success (Ok).
        return true;
    }
    err.assign((char*) errbuf.data());
    if (rc == 2) {   // typed unsupported: stock fallback, NOT counted as success.
        if (err.empty()) err = "Blood mf9 typed unsupported";
        g_mf9_status = Mf9Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood mf9 plan failed";
    g_mf9_status = Mf9Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::mf9 {

bool blood_mf9_enabled() {
    const char* e = std::getenv("BLOOD_MF9_ERNIE55_SESSION");
    return e != nullptr && std::string(e) == "1";
}
Mf9Status last_status() { return g_mf9_status; }
uint64_t call_count() { return g_mf9_calls.load(std::memory_order_relaxed); }

uint64_t blood_dsa_bytes_per_position(int64_t n_dsa, int64_t mla_kv_lora, int64_t mla_rope, int64_t idx_dim, bool fp8) {
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, (uint64_t) n_dsa);
    wr_u64(in.data(), 16, (uint64_t) mla_kv_lora);
    wr_u64(in.data(), 24, (uint64_t) mla_rope);
    wr_u64(in.data(), 32, (uint64_t) idx_dim);
    wr_u64(in.data(), 40, fp8 ? 1 : 0);
    if (!mf9_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) n_dsa; (void) mla_kv_lora; (void) mla_rope; (void) idx_dim; (void) fp8; return 0;
#endif
}

uint64_t blood_bytes_per_position(int64_t n_hca, int64_t n_dsa, int64_t hca_ratio, int64_t hca_head_dim, int64_t mla_kv_lora,
                                  int64_t mla_rope, int64_t idx_dim, bool fp8) {
#ifdef _WIN32
    std::vector<uint8_t> in(72, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, (uint64_t) n_hca);
    wr_u64(in.data(), 16, (uint64_t) n_dsa);
    wr_u64(in.data(), 24, (uint64_t) hca_ratio);
    wr_u64(in.data(), 32, (uint64_t) hca_head_dim);
    wr_u64(in.data(), 40, (uint64_t) mla_kv_lora);
    wr_u64(in.data(), 48, (uint64_t) mla_rope);
    wr_u64(in.data(), 56, (uint64_t) idx_dim);
    wr_u64(in.data(), 64, fp8 ? 1 : 0);
    if (!mf9_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) n_hca; (void) n_dsa; (void) hca_ratio; (void) hca_head_dim; (void) mla_kv_lora; (void) mla_rope; (void) idx_dim; (void) fp8; return 0;
#endif
}

int64_t blood_dsa_base_positions(int64_t asked, int64_t sessions) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, (uint64_t) asked);
    wr_u64(in.data(), 16, (uint64_t) sessions);
    if (!mf9_run(in, out, err)) return 0;
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) asked; (void) sessions; return 0;
#endif
}

int64_t blood_startup_positions(int64_t asked, int64_t sessions, int64_t kv_floor) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, (uint64_t) asked);
    wr_u64(in.data(), 16, (uint64_t) sessions);
    wr_u64(in.data(), 24, (uint64_t) kv_floor);
    if (!mf9_run(in, out, err)) return 0;
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) asked; (void) sessions; (void) kv_floor; return 0;
#endif
}

uint64_t blood_startup_kv_bytes(int64_t asked, int64_t n_hca, int64_t n_dsa, int64_t hca_ratio, int64_t hca_head_dim,
                                int64_t mla_kv_lora, int64_t mla_rope, int64_t idx_dim, bool fp8, int64_t sessions) {
#ifdef _WIN32
    std::vector<uint8_t> in(88, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, (uint64_t) asked);
    wr_u64(in.data(), 16, (uint64_t) n_hca);
    wr_u64(in.data(), 24, (uint64_t) n_dsa);
    wr_u64(in.data(), 32, (uint64_t) hca_ratio);
    wr_u64(in.data(), 40, (uint64_t) hca_head_dim);
    wr_u64(in.data(), 48, (uint64_t) mla_kv_lora);
    wr_u64(in.data(), 56, (uint64_t) mla_rope);
    wr_u64(in.data(), 64, (uint64_t) idx_dim);
    wr_u64(in.data(), 72, fp8 ? 1 : 0);
    wr_u64(in.data(), 80, (uint64_t) sessions);
    if (!mf9_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) asked; (void) n_hca; (void) n_dsa; (void) hca_ratio; (void) hca_head_dim; (void) mla_kv_lora; (void) mla_rope; (void) idx_dim; (void) fp8; (void) sessions; return 0;
#endif
}

PlanContext blood_plan_context(int64_t asked, int64_t max_pos, uint64_t free_vram, int64_t n_hca, int64_t n_dsa,
                               int64_t hca_ratio, int64_t hca_head_dim, int64_t mla_kv_lora, int64_t mla_rope,
                               int64_t idx_dim, bool fp8, int64_t sessions) {
#ifdef _WIN32
    std::vector<uint8_t> in(104, 0), out(24, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, (uint64_t) asked);
    wr_u64(in.data(), 16, (uint64_t) max_pos);
    wr_u64(in.data(), 24, free_vram);
    wr_u64(in.data(), 32, (uint64_t) n_hca);
    wr_u64(in.data(), 40, (uint64_t) n_dsa);
    wr_u64(in.data(), 48, (uint64_t) hca_ratio);
    wr_u64(in.data(), 56, (uint64_t) hca_head_dim);
    wr_u64(in.data(), 64, (uint64_t) mla_kv_lora);
    wr_u64(in.data(), 72, (uint64_t) mla_rope);
    wr_u64(in.data(), 80, (uint64_t) idx_dim);
    wr_u64(in.data(), 88, fp8 ? 1 : 0);
    wr_u64(in.data(), 96, (uint64_t) sessions);
    PlanContext p;
    if (!mf9_run(in, out, err)) return p;
    p.context = (int64_t) rd_u64(out.data(), 0);
    p.kv_bytes = rd_u64(out.data(), 8);
    p.error = (int) (int64_t) rd_u64(out.data(), 16);
    return p;
#else
    (void) asked; (void) max_pos; (void) free_vram; (void) n_hca; (void) n_dsa; (void) hca_ratio; (void) hca_head_dim; (void) mla_kv_lora; (void) mla_rope; (void) idx_dim; (void) fp8; (void) sessions; return {};
#endif
}

}  // namespace basalt::core::mf9
