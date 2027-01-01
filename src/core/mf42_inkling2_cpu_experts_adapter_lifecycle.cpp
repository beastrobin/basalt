// src/core/mf42_inkling2_cpu_experts_adapter_lifecycle.cpp - the MF42 Inkling2 host lifecycle scheduling / adapter / metadata
// operations Blood ABI bridge. Loads blood_m193.dll once, packs each mode's flat input the pure Blood
// mf42_inkling2_cpu_experts_adapter_lifecycle export expects and hands the decision back. The stock inkling2 adapter.cpp
// (reads_beside) + cpu_experts.cpp (CpuExperts::make geometry validate, CpuExperts::make expert format validate,
// CpuExperts::leave, CpuExperts::run max_peer_rows, CpuExperts::run peer kind, CpuExperts::serve take_rows) consume it under
// BLOOD_MF42_INKLING2_CPU_EXPERTS_ADAPTER_LIFECYCLE=1; a missing DLL or a Blood error falls back to stock (safe).
#include "basalt/core/mf42_inkling2_cpu_experts_adapter_lifecycle.hpp"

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

std::atomic<uint64_t> g_mf42_calls{0};
thread_local basalt::core::mf42::Mf42Status g_mf42_status = basalt::core::mf42::Mf42Status::Ok;

#ifdef _WIN32
typedef uint64_t (*Mf42Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
Mf42Fn g_mf42 = nullptr;
bool g_mf42_tried = false;
bool mf42_load(std::string& err) {
    if (g_mf42 != nullptr) return true;
    if (g_mf42_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_mf42_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_MF42_INKLING2_CPU_EXPERTS_ADAPTER_LIFECYCLE=1 but blood_m193.dll did not load"; return false; }
    g_mf42 = (Mf42Fn) GetProcAddress(h, "mf42_inkling2_cpu_experts_adapter_lifecycle");
    if (g_mf42 == nullptr) { err = "blood_m193.dll is missing mf42_inkling2_cpu_experts_adapter_lifecycle"; return false; }
    return true;
}
bool mf42_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    using basalt::core::mf42::Mf42Status;
    if (!mf42_load(err)) { g_mf42_status = Mf42Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_mf42(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_mf42_status = Mf42Status::Exc; err = "Blood mf42 dispatch threw"; return false;
    }
    if (rc == 0) {
        g_mf42_status = Mf42Status::Ok;
        g_mf42_calls.fetch_add(1, std::memory_order_relaxed);   // count only success (Ok).
        return true;
    }
    err.assign((char*) errbuf.data());
    if (rc == 2) {   // typed unsupported: stock fallback, NOT counted as success.
        if (err.empty()) err = "Blood mf42 typed unsupported";
        g_mf42_status = Mf42Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood mf42 plan failed";
    g_mf42_status = Mf42Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::mf42 {

bool blood_mf42_enabled() {
    const char* e = std::getenv("BLOOD_MF42_INKLING2_CPU_EXPERTS_ADAPTER_LIFECYCLE");
    return e != nullptr && std::string(e) == "1";
}
Mf42Status last_status() { return g_mf42_status; }
uint64_t call_count() { return g_mf42_calls.load(std::memory_order_relaxed); }

uint64_t blood_reads_beside(uint64_t gpu_mode_all_ws) {
#ifdef _WIN32
    std::vector<uint8_t> in(16, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, gpu_mode_all_ws);
    if (!mf42_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) gpu_mode_all_ws; return 0;
#endif
}

uint64_t blood_cpu_experts_geometry_validate(uint64_t n_embd, uint64_t kWidth, uint64_t n_layers, uint64_t n_used,
                                             uint64_t kBatchRows, uint64_t kMaxPairs) {
#ifdef _WIN32
    std::vector<uint8_t> in(56, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, n_embd);
    wr_u64(in.data(), 16, kWidth);
    wr_u64(in.data(), 24, n_layers);
    wr_u64(in.data(), 32, n_used);
    wr_u64(in.data(), 40, kBatchRows);
    wr_u64(in.data(), 48, kMaxPairs);
    if (!mf42_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) n_embd; (void) kWidth; (void) n_layers; (void) n_used; (void) kBatchRows; (void) kMaxPairs; return 0;
#endif
}

uint64_t blood_cpu_experts_expert_format_validate(uint64_t q2_native, uint64_t f_bytes, uint64_t blob_bytes) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, q2_native);
    wr_u64(in.data(), 16, f_bytes);
    wr_u64(in.data(), 24, blob_bytes);
    if (!mf42_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) q2_native; (void) f_bytes; (void) blob_bytes; return 0;
#endif
}

uint64_t blood_cpu_experts_leave(uint64_t gate_leave, uint64_t released) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, gate_leave);
    wr_u64(in.data(), 16, released);
    if (!mf42_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) gate_leave; (void) released; return 0;
#endif
}

uint64_t blood_cpu_experts_max_peer_rows(int64_t k, uint64_t kPeerCap) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, (uint64_t) k);
    wr_u64(in.data(), 16, kPeerCap);
    if (!mf42_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) k; (void) kPeerCap; return 0;
#endif
}

uint64_t blood_cpu_experts_peer_kind(int64_t e, int64_t n_expert, uint64_t peer_serves) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, (uint64_t) e);
    wr_u64(in.data(), 16, (uint64_t) n_expert);
    wr_u64(in.data(), 24, peer_serves);
    if (!mf42_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) e; (void) n_expert; (void) peer_serves; return 0;
#endif
}

uint64_t blood_cpu_experts_take_rows(uint64_t raised, uint64_t taken) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 6);
    wr_u64(in.data(), 8, raised);
    wr_u64(in.data(), 16, taken);
    if (!mf42_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) raised; (void) taken; return 0;
#endif
}

}  // namespace basalt::core::mf42
