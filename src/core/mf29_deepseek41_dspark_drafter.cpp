// src/core/mf29_deepseek41_dspark_drafter.cpp - the MF29 DeepSeek v4 dspark drafter actual nonCUDA host state/control
// Blood ABI bridge. Loads blood_m193.dll once, packs each mode's flat input the pure Blood
// mf29_deepseek41_dspark_drafter export expects and hands the decision back. The stock deepseek41 dspark.cpp
// DsparkDrafter::create dims / feature_floats / open_window / inject ring + dspark_load.cpp kept_experts keep consume it
// under BLOOD_MF29_DEEPSEEK41_DSPARK_DRAFTER=1; a missing DLL or a Blood error falls back to stock (safe).
#include "basalt/core/mf29_deepseek41_dspark_drafter.hpp"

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

std::atomic<uint64_t> g_mf29_calls{0};
thread_local basalt::core::mf29::Mf29Status g_mf29_status = basalt::core::mf29::Mf29Status::Ok;

#ifdef _WIN32
typedef uint64_t (*Mf29Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
Mf29Fn g_mf29 = nullptr;
bool g_mf29_tried = false;
bool mf29_load(std::string& err) {
    if (g_mf29 != nullptr) return true;
    if (g_mf29_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_mf29_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_MF29_DEEPSEEK41_DSPARK_DRAFTER=1 but blood_m193.dll did not load"; return false; }
    g_mf29 = (Mf29Fn) GetProcAddress(h, "mf29_deepseek41_dspark_drafter");
    if (g_mf29 == nullptr) { err = "blood_m193.dll is missing mf29_deepseek41_dspark_drafter"; return false; }
    return true;
}
bool mf29_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    using basalt::core::mf29::Mf29Status;
    if (!mf29_load(err)) { g_mf29_status = Mf29Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_mf29(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_mf29_status = Mf29Status::Exc; err = "Blood mf29 dispatch threw"; return false;
    }
    if (rc == 0) {
        g_mf29_status = Mf29Status::Ok;
        g_mf29_calls.fetch_add(1, std::memory_order_relaxed);   // count only success (Ok).
        return true;
    }
    err.assign((char*) errbuf.data());
    if (rc == 2) {   // typed unsupported: stock fallback, NOT counted as success.
        if (err.empty()) err = "Blood mf29 typed unsupported";
        g_mf29_status = Mf29Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood mf29 plan failed";
    g_mf29_status = Mf29Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::mf29 {

bool blood_mf29_enabled() {
    const char* e = std::getenv("BLOOD_MF29_DEEPSEEK41_DSPARK_DRAFTER");
    return e != nullptr && std::string(e) == "1";
}
Mf29Status last_status() { return g_mf29_status; }
uint64_t call_count() { return g_mf29_calls.load(std::memory_order_relaxed); }

DsparkCreateDimsCheck blood_dspark_create_dims(int64_t windows) {
#ifdef _WIN32
    std::vector<uint8_t> in(16, 0), out(24, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, (uint64_t) windows);
    DsparkCreateDimsCheck r{0, 0, 0};
    if (!mf29_run(in, out, err)) return r;
    r.n_win = rd_u64(out.data(), 0);
    r.batch_cap = rd_u64(out.data(), 8);
    r.mws_rows = rd_u64(out.data(), 16);
    return r;
#else
    (void) windows; return {0, 0, 0};
#endif
}

uint64_t blood_dspark_feature_floats(uint64_t n_target_layers) {
#ifdef _WIN32
    std::vector<uint8_t> in(16, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, n_target_layers);
    if (!mf29_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) n_target_layers; return 0;
#endif
}

int64_t blood_dspark_open_window(int64_t opened, int64_t ring_size) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, (uint64_t) opened);
    wr_u64(in.data(), 16, (uint64_t) ring_size);
    if (!mf29_run(in, out, err)) return -1;
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) opened; (void) ring_size; return -1;
#endif
}

DsparkInjectRingCheck blood_dspark_inject_ring(int64_t pos0, int64_t rr, int64_t j, uint64_t k_window_slots) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(24, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, (uint64_t) pos0);
    wr_u64(in.data(), 16, (uint64_t) rr);
    wr_u64(in.data(), 24, (uint64_t) j);
    wr_u64(in.data(), 32, k_window_slots);
    DsparkInjectRingCheck r{0, 0, 0};
    if (!mf29_run(in, out, err)) return r;
    r.p = rd_u64(out.data(), 0);
    r.ring_slot = rd_u64(out.data(), 8);
    r.ring_val = rd_u64(out.data(), 16);
    return r;
#else
    (void) pos0; (void) rr; (void) j; (void) k_window_slots; return {0, 0, 0};
#endif
}

DsparkInjectDeviceValidateCheck blood_dspark_inject_device_validate(int64_t w, int64_t ring_size, int64_t n_rows) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, (uint64_t) w);
    wr_u64(in.data(), 16, (uint64_t) ring_size);
    wr_u64(in.data(), 24, (uint64_t) n_rows);
    DsparkInjectDeviceValidateCheck r{false, 0};
    if (!mf29_run(in, out, err)) return r;
    r.ok = rd_u64(out.data(), 0) != 0;
    r.error_code = (int) rd_u64(out.data(), 8);
    return r;
#else
    (void) w; (void) ring_size; (void) n_rows; return {false, 0};
#endif
}

uint64_t blood_dspark_kept_experts_keep(bool why_empty, int64_t asked, int64_t k_experts) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, why_empty ? 1 : 0);
    wr_u64(in.data(), 16, (uint64_t) asked);
    wr_u64(in.data(), 24, (uint64_t) k_experts);
    if (!mf29_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) why_empty; (void) asked; (void) k_experts; return 0;
#endif
}

}  // namespace basalt::core::mf29
