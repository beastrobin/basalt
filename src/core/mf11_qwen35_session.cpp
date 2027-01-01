// src/core/mf11_qwen35_session.cpp - the MF11 Qwen3.5 / Qwen3.8 dense runtime loader memory plan / sizing Blood
// ABI bridge. Loads blood_m193.dll once, packs each decision's flat input the pure Blood mf11_qwen35_session
// export expects and hands the decision back. The stock qwen35 loaded.cpp (weight_bytes, split_keep) +
// memory_plan.cpp (plan_split_memory kv.layer session_layer_bytes, plan_memory moe layer bytes / need_b /
// copies_layer) consume it under BLOOD_MF11_QWEN35_SESSION=1; a missing DLL or a Blood error falls back to stock
// (safe).
#include "basalt/core/mf11_qwen35_session.hpp"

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

std::atomic<uint64_t> g_mf11_calls{0};
thread_local basalt::core::mf11::Mf11Status g_mf11_status = basalt::core::mf11::Mf11Status::Ok;

#ifdef _WIN32
typedef uint64_t (*Mf11Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
Mf11Fn g_mf11 = nullptr;
bool g_mf11_tried = false;
bool mf11_load(std::string& err) {
    if (g_mf11 != nullptr) return true;
    if (g_mf11_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_mf11_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_MF11_QWEN35_SESSION=1 but blood_m193.dll did not load"; return false; }
    g_mf11 = (Mf11Fn) GetProcAddress(h, "mf11_qwen35_session");
    if (g_mf11 == nullptr) { err = "blood_m193.dll is missing mf11_qwen35_session"; return false; }
    return true;
}
bool mf11_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    using basalt::core::mf11::Mf11Status;
    if (!mf11_load(err)) { g_mf11_status = Mf11Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_mf11(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_mf11_status = Mf11Status::Exc; err = "Blood mf11 dispatch threw"; return false;
    }
    if (rc == 0) {
        g_mf11_status = Mf11Status::Ok;
        g_mf11_calls.fetch_add(1, std::memory_order_relaxed);   // count only success (Ok).
        return true;
    }
    err.assign((char*) errbuf.data());
    if (rc == 2) {   // typed unsupported: stock fallback, NOT counted as success.
        if (err.empty()) err = "Blood mf11 typed unsupported";
        g_mf11_status = Mf11Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood mf11 plan failed";
    g_mf11_status = Mf11Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::mf11 {

bool blood_mf11_enabled() {
    const char* e = std::getenv("BLOOD_MF11_QWEN35_SESSION");
    return e != nullptr && std::string(e) == "1";
}
Mf11Status last_status() { return g_mf11_status; }
uint64_t call_count() { return g_mf11_calls.load(std::memory_order_relaxed); }

uint64_t blood_weight_bytes(uint64_t payload_bytes) {
#ifdef _WIN32
    std::vector<uint8_t> in(16, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, payload_bytes);
    if (!mf11_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) payload_bytes; return 0;
#endif
}

uint64_t blood_split_keep(int64_t card, int64_t reserve_mib) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, (uint64_t) card);
    wr_u64(in.data(), 16, (uint64_t) reserve_mib);
    if (!mf11_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) card; (void) reserve_mib; return 0;
#endif
}

uint64_t blood_session_layer_bytes(uint64_t slots, uint64_t per_slot) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, slots);
    wr_u64(in.data(), 16, per_slot);
    if (!mf11_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) slots; (void) per_slot; return 0;
#endif
}

uint64_t blood_moe_layer_bytes(uint64_t blob_bytes, uint64_t moe_experts) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, blob_bytes);
    wr_u64(in.data(), 16, moe_experts);
    if (!mf11_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) blob_bytes; (void) moe_experts; return 0;
#endif
}

uint64_t blood_need_b(uint64_t shared_bytes, uint64_t full_s, bool kv_pool, uint64_t sessions) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, shared_bytes);
    wr_u64(in.data(), 16, full_s);
    wr_u64(in.data(), 24, kv_pool ? 1 : 0);
    wr_u64(in.data(), 32, sessions);
    if (!mf11_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) shared_bytes; (void) full_s; (void) kv_pool; (void) sessions; return 0;
#endif
}

uint64_t blood_copies_layer(uint64_t copies_per_layer, uint64_t layers) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, copies_per_layer);
    wr_u64(in.data(), 16, layers);
    if (!mf11_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) copies_per_layer; (void) layers; return 0;
#endif
}

}  // namespace basalt::core::mf11
