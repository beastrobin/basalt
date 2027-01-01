// src/core/m220_blood_kv_admission.cpp - the M220 KV admission Blood ABI bridge. Loads
// blood_m193.dll once, packs each admission decision's flat input the pure Blood m220_kv_admission
// export expects and hands the decision back. The stock KV pool / reservoir code consumes it under
// BLOOD_M220_KV_ADMISSION=1; a missing DLL or a Blood error is fatal (fail closed).
#include "basalt/core/m220_blood_kv_admission.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>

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
int64_t rd_i64(const uint8_t* b, size_t off) { int64_t v = 0; memcpy(&v, b + off, 8); return v; }

std::atomic<uint64_t> g_m220_calls{0};
#ifdef _WIN32
typedef uint64_t (*M220Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
M220Fn g_m220 = nullptr;
bool g_m220_tried = false;
bool m220_load(std::string& err) {
    if (g_m220 != nullptr) return true;
    if (g_m220_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_m220_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_M220_KV_ADMISSION=1 but blood_m193.dll did not load"; return false; }
    g_m220 = (M220Fn) GetProcAddress(h, "m220_kv_admission");
    if (g_m220 == nullptr) { err = "blood_m193.dll is missing m220_kv_admission"; return false; }
    return true;
}
bool m220_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    if (!m220_load(err)) return false;
    std::vector<uint8_t> errbuf(512, 0);
    g_m220_calls.fetch_add(1, std::memory_order_relaxed);
    const uint64_t rc = g_m220(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    if (rc != 0) {
        err = std::string((char*) errbuf.data());
        if (err.empty()) err = "Blood KV admission failed";
        return false;
    }
    return true;
}
#endif
}  // namespace

namespace basalt::core::m220 {

bool blood_kv_admission_enabled() {
    const char* e = std::getenv("BLOOD_M220_KV_ADMISSION");
    return e != nullptr && std::string(e) == "1";
}
uint64_t call_count() { return g_m220_calls.load(std::memory_order_relaxed); }

ReservoirHold blood_reservoir_hold(uint64_t bytes, uint64_t granule, uint64_t owned, uint64_t floor) {
    ReservoirHold r;
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(32, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, bytes);
    wr_u64(in.data(), 16, granule);
    wr_u64(in.data(), 24, owned);
    wr_u64(in.data(), 32, floor);
    if (!m220_run(in, out, err)) return r;   // fail closed: no pages, not ok
    r.pages = rd_u64(out.data(), 0);
    r.lack = rd_u64(out.data(), 8);
    r.new_floor = rd_u64(out.data(), 16);
    r.ok = rd_u64(out.data(), 24) != 0;
#endif
    return r;
}

ReservoirTake blood_reservoir_take(uint64_t free_count, uint64_t owned) {
    ReservoirTake r;
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, free_count);
    wr_u64(in.data(), 16, owned);
    if (!m220_run(in, out, err)) return r;
    r.create = rd_u64(out.data(), 0) != 0;
    r.new_owned = rd_u64(out.data(), 8);
#endif
    return r;
}

ReservoirGive blood_reservoir_give(uint64_t owned, uint64_t floor) {
    ReservoirGive r;
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, owned);
    wr_u64(in.data(), 16, floor);
    if (!m220_run(in, out, err)) return r;
    r.keep = rd_u64(out.data(), 0) != 0;
    r.new_owned = rd_u64(out.data(), 8);
#endif
    return r;
}

BackAdmit blood_back_admit(int64_t backed, int64_t positions, uint64_t unmapped, uint64_t pool_free,
                           const std::vector<uint64_t>& per_cell, const std::vector<uint64_t>& fixed,
                           const std::vector<uint64_t>& capacity, const std::vector<uint64_t>& growth,
                           const std::vector<uint8_t>& host_vmm) {
    BackAdmit r;
#ifdef _WIN32
    const uint64_t n = per_cell.size();
    const size_t in_sz = 48 + n * 8 * 5;
    std::vector<uint8_t> in(in_sz, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, (uint64_t) backed);
    wr_u64(in.data(), 16, (uint64_t) positions);
    wr_u64(in.data(), 24, unmapped);
    wr_u64(in.data(), 32, n);
    wr_u64(in.data(), 40, pool_free);
    for (uint64_t i = 0; i < n; ++i) {
        wr_u64(in.data(), 48 + i * 8, per_cell[i]);
        wr_u64(in.data(), 48 + (n + i) * 8, fixed[i]);
        wr_u64(in.data(), 48 + (2 * n + i) * 8, capacity[i]);
        wr_u64(in.data(), 48 + (3 * n + i) * 8, growth[i]);
        wr_u64(in.data(), 48 + (4 * n + i) * 8, host_vmm[i]);
    }
    std::vector<uint8_t> out(16 + n * 8, 0);
    if (!m220_run(in, out, err)) return r;   // fail closed: grow 0, not rejected, no want_bytes
    r.grow = rd_u64(out.data(), 0);
    r.rejected = rd_u64(out.data(), 8) != 0;
    r.want_bytes.assign(n, 0);
    for (uint64_t i = 0; i < n; ++i) r.want_bytes[i] = rd_u64(out.data(), 16 + i * 8);
#endif
    return r;
}

uint64_t blood_trim_give(uint64_t freed, int64_t positions, uint64_t unmapped) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, freed);
    wr_u64(in.data(), 16, (uint64_t) positions);
    wr_u64(in.data(), 24, unmapped);
    if (!m220_run(in, out, err)) return 0;   // fail closed
    return rd_u64(out.data(), 0);
#else
    (void) freed; (void) positions; (void) unmapped;
    return 0;
#endif
}

HoldRoom blood_hold_room(uint64_t floor_bytes, uint64_t budget, uint64_t free, uint64_t reservoir_owned,
                         uint64_t after) {
    HoldRoom r;
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, floor_bytes);
    wr_u64(in.data(), 16, budget);
    wr_u64(in.data(), 24, free);
    wr_u64(in.data(), 32, reservoir_owned);
    wr_u64(in.data(), 40, after);
    if (!m220_run(in, out, err)) return r;   // fail closed: room 0, not admitted
    r.room = rd_u64(out.data(), 0);
    r.admitted = rd_u64(out.data(), 8) != 0;
#endif
    return r;
}

}  // namespace basalt::core::m220