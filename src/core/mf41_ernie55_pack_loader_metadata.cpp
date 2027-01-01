// src/core/mf41_ernie55_pack_loader_metadata.cpp - the MF41 ERNIE55 host-side loader / metadata operations Blood ABI bridge.
// Loads blood_m193.dll once, packs each mode's flat input the pure Blood mf41_ernie55_pack_loader_metadata export expects and
// hands the decision back. The stock ernie55 pack.cpp (is_exl3_or_pair1, valid_expert_pair, f32_range_is_bf16) consumes it
// under BLOOD_MF41_ERNIE55_PACK_LOADER_METADATA=1; a missing DLL or a Blood error falls back to stock (safe).
#include "basalt/core/mf41_ernie55_pack_loader_metadata.hpp"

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

std::atomic<uint64_t> g_mf41_calls{0};
thread_local basalt::core::mf41::Mf41Status g_mf41_status = basalt::core::mf41::Mf41Status::Ok;

#ifdef _WIN32
typedef uint64_t (*Mf41Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
Mf41Fn g_mf41 = nullptr;
bool g_mf41_tried = false;
bool mf41_load(std::string& err) {
    if (g_mf41 != nullptr) return true;
    if (g_mf41_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_mf41_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_MF41_ERNIE55_PACK_LOADER_METADATA=1 but blood_m193.dll did not load"; return false; }
    g_mf41 = (Mf41Fn) GetProcAddress(h, "mf41_ernie55_pack_loader_metadata");
    if (g_mf41 == nullptr) { err = "blood_m193.dll is missing mf41_ernie55_pack_loader_metadata"; return false; }
    return true;
}
bool mf41_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    using basalt::core::mf41::Mf41Status;
    if (!mf41_load(err)) { g_mf41_status = Mf41Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_mf41(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_mf41_status = Mf41Status::Exc; err = "Blood mf41 dispatch threw"; return false;
    }
    if (rc == 0) {
        g_mf41_status = Mf41Status::Ok;
        g_mf41_calls.fetch_add(1, std::memory_order_relaxed);   // count only success (Ok).
        return true;
    }
    err.assign((char*) errbuf.data());
    if (rc == 2) {   // typed unsupported: stock fallback, NOT counted as success.
        if (err.empty()) err = "Blood mf41 typed unsupported";
        g_mf41_status = Mf41Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood mf41 plan failed";
    g_mf41_status = Mf41Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::mf41 {

bool blood_mf41_enabled() {
    const char* e = std::getenv("BLOOD_MF41_ERNIE55_PACK_LOADER_METADATA");
    return e != nullptr && std::string(e) == "1";
}
Mf41Status last_status() { return g_mf41_status; }
uint64_t call_count() { return g_mf41_calls.load(std::memory_order_relaxed); }

uint64_t blood_is_exl3_or_pair1(uint64_t exl3_supported, uint64_t stq_pair_supported) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, exl3_supported);
    wr_u64(in.data(), 16, stq_pair_supported);
    if (!mf41_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) exl3_supported; (void) stq_pair_supported; return 0;
#endif
}

uint64_t blood_valid_expert_pair_mxfp4(uint64_t gu_is_mxfp4, uint64_t d_is_mxfp4) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, gu_is_mxfp4);
    wr_u64(in.data(), 16, d_is_mxfp4);
    if (!mf41_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) gu_is_mxfp4; (void) d_is_mxfp4; return 0;
#endif
}

uint64_t blood_valid_expert_pair_exl3(uint64_t exl3_gu, uint64_t exl3_d) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, exl3_gu);
    wr_u64(in.data(), 16, exl3_d);
    if (!mf41_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) exl3_gu; (void) exl3_d; return 0;
#endif
}

uint64_t blood_valid_expert_pair_stq(uint64_t stq_gu, uint64_t stq_d) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, stq_gu);
    wr_u64(in.data(), 16, stq_d);
    if (!mf41_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) stq_gu; (void) stq_d; return 0;
#endif
}

uint64_t blood_valid_expert_pair_total(uint64_t mxfp4_pair, uint64_t exl3_pair, uint64_t stq_pair) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, mxfp4_pair);
    wr_u64(in.data(), 16, exl3_pair);
    wr_u64(in.data(), 24, stq_pair);
    if (!mf41_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) mxfp4_pair; (void) exl3_pair; (void) stq_pair; return 0;
#endif
}

uint64_t blood_f32_range_bf16_validate(int64_t fd, uint64_t bytes) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, (uint64_t) fd);
    wr_u64(in.data(), 16, bytes);
    if (!mf41_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) fd; (void) bytes; return 0;
#endif
}

uint64_t blood_f32_range_bf16_exact(uint64_t any_low_bits_nonzero) {
#ifdef _WIN32
    std::vector<uint8_t> in(16, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 6);
    wr_u64(in.data(), 8, any_low_bits_nonzero);
    if (!mf41_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) any_low_bits_nonzero; return 0;
#endif
}

}  // namespace basalt::core::mf41
