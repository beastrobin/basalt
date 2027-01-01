// src/core/mf1_blood_mistral5_pack.cpp - the MF1 Mistral5 pack geometry + expert-admission planning
// Blood ABI bridge. Loads blood_m193.dll once, packs each decision's flat input the pure Blood
// mf1_mistral5_pack export expects and hands the decision back. The stock mistral5 pack.hpp /
// places.hpp (free of CUDA) consume it under BLOOD_MF1_MISTRAL5_PACK=1; a missing DLL or a Blood
// error falls back to stock (safe), a business-illegal input is a clean Blood result (0).
#include "basalt/core/mf1_blood_mistral5_pack.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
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

std::atomic<uint64_t> g_mf1_calls{0};
thread_local basalt::core::mf1::Mf1Status g_mf1_status = basalt::core::mf1::Mf1Status::Ok;

#ifdef _WIN32
typedef uint64_t (*Mf1Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
Mf1Fn g_mf1 = nullptr;
bool g_mf1_tried = false;
bool mf1_load(std::string& err) {
    if (g_mf1 != nullptr) return true;
    if (g_mf1_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_mf1_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_MF1_MISTRAL5_PACK=1 but blood_m193.dll did not load"; return false; }
    g_mf1 = (Mf1Fn) GetProcAddress(h, "mf1_mistral5_pack");
    if (g_mf1 == nullptr) { err = "blood_m193.dll is missing mf1_mistral5_pack"; return false; }
    return true;
}
// Runs the Blood export, setting the typed run status. Returns false on DllFail / BloodErr /
// Truncated / Exc (the caller falls back to stock). A clean Blood result (rc == 0) is Ok even for a
// business-illegal input (the export wrote its own 0 / reject value).
bool mf1_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err, size_t expect_out = 0) {
    using basalt::core::mf1::Mf1Status;
    if (!mf1_load(err)) { g_mf1_status = Mf1Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_mf1(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_mf1_status = Mf1Status::Exc; err = "Blood mf1 dispatch threw"; return false;
    }
    if (rc != 0) {
        err.assign((char*) errbuf.data());
        if (err.empty()) err = "Blood mf1 plan failed";
        g_mf1_status = Mf1Status::BloodErr; return false;
    }
    if (expect_out != 0 && out.size() < expect_out) { g_mf1_status = Mf1Status::Truncated; return false; }   // M286: the output buffer is too short for the mode
    g_mf1_calls.fetch_add(1, std::memory_order_relaxed);   // M286: count SUCCESSFUL blood plans only (not DllFail/BloodErr/Truncated/Exc)
    g_mf1_status = Mf1Status::Ok;
    return true;
}
#endif
}  // namespace

namespace basalt::core::mf1 {

bool blood_mf1_enabled() {
    const char* e = std::getenv("BLOOD_MF1_MISTRAL5_PACK");
    return e != nullptr && std::string(e) == "1";
}
Mf1Status last_status() { return g_mf1_status; }
uint64_t call_count() { return g_mf1_calls.load(std::memory_order_relaxed); }

uint64_t blood_mx8_bytes(int64_t rows, int64_t K) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, (uint64_t) rows);
    wr_u64(in.data(), 16, (uint64_t) K);
    if (!mf1_run(in, out, err, 8)) return 0;   // M286: mode 0 mx8_bytes expects 8 out bytes
    return rd_u64(out.data(), 0);
#else
    (void) rows; (void) K; return 0;
#endif
}

uint64_t blood_admit_claims(int64_t n_rows) {
#ifdef _WIN32
    std::vector<uint8_t> in(16, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, (uint64_t) n_rows);
    if (!mf1_run(in, out, err, 8)) return 0;   // M286: mode 1 admit_claims expects 8
    return rd_u64(out.data(), 0);
#else
    (void) n_rows; return 0;
#endif
}

int64_t blood_promote_cap(int64_t kept_n) {
#ifdef _WIN32
    std::vector<uint8_t> in(16, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, (uint64_t) kept_n);
    if (!mf1_run(in, out, err, 8)) return 0;   // M286: mode 2 promote_cap expects 8
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) kept_n; return 0;
#endif
}

uint32_t blood_slot_weight(int64_t layer) {
#ifdef _WIN32
    std::vector<uint8_t> in(16, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, (uint64_t) layer);
    if (!mf1_run(in, out, err, 8)) return 0;   // M286: mode 3 slot_weight expects 8
    return (uint32_t) rd_u64(out.data(), 0);
#else
    (void) layer; return 0;
#endif
}

int blood_admit_margin() {
#ifdef _WIN32
    std::vector<uint8_t> in(8, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    if (!mf1_run(in, out, err, 8)) return 0;   // M286: mode 4 admit_margin expects 8
    return (int) rd_u64(out.data(), 0);
#else
    return 0;
#endif
}

int blood_victim_half_life() {
#ifdef _WIN32
    std::vector<uint8_t> in(8, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    if (!mf1_run(in, out, err, 8)) return 0;   // M286: mode 5 victim_half_life expects 8
    return (int) rd_u64(out.data(), 0);
#else
    return 0;
#endif
}

int blood_place_index(int64_t mixer, int64_t at) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 6);
    wr_u64(in.data(), 8, (uint64_t) mixer);
    wr_u64(in.data(), 16, (uint64_t) at);
    if (!mf1_run(in, out, err, 8)) return 0;   // M286: mode 6 place_index expects 8
    return (int) rd_u64(out.data(), 0);
#else
    (void) mixer; (void) at; return 0;
#endif
}

void blood_geometry_layer_counts(const std::vector<int64_t>& kinds, int64_t& sdsa, int64_t& gdp) {
#ifdef _WIN32
    const uint64_t n = kinds.size();
    std::vector<uint8_t> in(16 + n * 8, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 7);
    wr_u64(in.data(), 8, n);
    for (uint64_t i = 0; i < n; ++i) wr_u64(in.data(), 16 + i * 8, (uint64_t) kinds[i]);
    sdsa = 0; gdp = 0;
    if (!mf1_run(in, out, err, 16)) return;   // M286: mode 7 geometry_layer_counts expects 16
    sdsa = (int64_t) rd_u64(out.data(), 0);
    gdp = (int64_t) rd_u64(out.data(), 8);
#else
    (void) kinds; sdsa = 0; gdp = 0;
#endif
}

}  // namespace basalt::core::mf1
