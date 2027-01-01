// src/core/m210_blood_plan.cpp - the M210 LoadPlan host-planning Blood ABI bridge. Loads
// blood_m193.dll once, packs the LoadItem queue + the file count + the host-memory inputs into the
// flat input the pure Blood m210_plan_load export expects, and hands the planned queue (the
// adjacent-merge result), the plan byte totals, counted and the page-cache admission back. The
// stock Loader::run consumes it under BLOOD_M210_BLOOD_PLAN=1; a missing DLL or a Blood validation
// error is fatal (fail closed), never a silent fallback to the C++ planning.
#include "basalt/core/m210_blood_plan.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>

using basalt::core::Conv;
using basalt::core::LoadItem;

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

namespace {
typedef uint64_t (*M210Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
M210Fn g_m210 = nullptr;
std::atomic<uint64_t> g_m210_calls{0};
bool g_m210_tried = false;

bool m210_load(std::string& err) {
    if (g_m210 != nullptr) return true;
    if (g_m210_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_m210_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_M210_BLOOD_PLAN=1 but blood_m193.dll did not load"; return false; }
    g_m210 = (M210Fn)GetProcAddress(h, "m210_plan_load");
    if (g_m210 == nullptr) { err = "blood_m193.dll is missing m210_plan_load"; return false; }
    return true;
}

const size_t M210_ITEM_SZ = 104;

void wr_u64(uint8_t* b, size_t off, uint64_t v) { memcpy(b + off, &v, 8); }
uint64_t rd_u64(const uint8_t* b, size_t off) { uint64_t v = 0; memcpy(&v, b + off, 8); return v; }
int64_t rd_i64(const uint8_t* b, size_t off) { int64_t v = 0; memcpy(&v, b + off, 8); return v; }

// pack one LoadItem into a 104-byte flat record.
void pack_item(uint8_t* r, const LoadItem& it) {
    wr_u64(r, 0, (uint64_t) it.file);
    wr_u64(r, 8, it.off);
    wr_u64(r, 16, it.bytes);
    wr_u64(r, 24, (uint64_t) (uintptr_t) it.from);
    wr_u64(r, 32, (uint64_t) it.from_device);
    wr_u64(r, 40, (uint64_t) (uintptr_t) it.host);
    wr_u64(r, 48, (uint64_t) (uintptr_t) it.dev);
    wr_u64(r, 56, (uint64_t) it.device);
    wr_u64(r, 64, (uint64_t) it.conv);
    wr_u64(r, 72, it.count);
    wr_u64(r, 80, (uint64_t) (uintptr_t) it.part);
    wr_u64(r, 88, (uint64_t) (uintptr_t) it.span.get());
    wr_u64(r, 96, (uint64_t) (uintptr_t) it.ready.get());
}

// rebuild a LoadItem from a 104-byte flat record.
LoadItem unpack_item(const uint8_t* r) {
    LoadItem it;
    it.file = (int) rd_i64(r, 0);
    it.off = rd_u64(r, 8);
    it.bytes = rd_u64(r, 16);
    it.from = (const uint8_t*) (uintptr_t) rd_u64(r, 24);
    it.from_device = (int) rd_i64(r, 32);
    it.host = (uint8_t*) (uintptr_t) rd_u64(r, 40);
    it.dev = (void*) (uintptr_t) rd_u64(r, 48);
    it.device = (int) rd_i64(r, 56);
    it.conv = (Conv) rd_u64(r, 64);
    it.count = rd_u64(r, 72);
    it.part = (const char*) (uintptr_t) rd_u64(r, 80);
    // span / ready are shared_ptr completion handles; the planning only compares them for equality,
    // so the plan carries their addresses and the caller's queue keeps the originals.
    return it;
}
}  // namespace

namespace basalt::core::m210 {

bool blood_plan_enabled() {
    const char* e = std::getenv("BLOOD_M210_BLOOD_PLAN");
    return e != nullptr && std::string(e) == "1";
}

bool blood_plan_load(const std::vector<LoadItem>& items, uint64_t n_files, uint64_t avail_mem,
                     uint64_t avail_ram, uint64_t cg_lim, uint64_t kmin, uint64_t kmargin,
                     BloodPlan& out, std::string& err) {
    if (!m210_load(err)) return false;
    const size_t in_sz = 56 + items.size() * M210_ITEM_SZ;
    std::vector<uint8_t> in(in_sz, 0);
    wr_u64(in.data(), 0, items.size());
    wr_u64(in.data(), 8, n_files);
    wr_u64(in.data(), 16, avail_mem);
    wr_u64(in.data(), 24, avail_ram);
    wr_u64(in.data(), 32, cg_lim);
    wr_u64(in.data(), 40, kmin);
    wr_u64(in.data(), 48, kmargin);
    for (size_t i = 0; i < items.size(); ++i) pack_item(in.data() + 56 + i * M210_ITEM_SZ, items[i]);

    // the merged queue can hold at most the input items; size the output generously.
    const size_t out_sz = 40 + (items.size() + 1) * M210_ITEM_SZ;
    std::vector<uint8_t> outbuf(out_sz, 0);
    std::vector<uint8_t> errbuf(512, 0);
    g_m210_calls.fetch_add(1, std::memory_order_relaxed);
    const uint64_t rc = g_m210(in.data(), in.size(), outbuf.data(), outbuf.size(), errbuf.data(),
                               errbuf.size());
    if (rc != 0) {
        err = std::string((char*) errbuf.data());
        if (err.empty()) err = "Blood load plan failed";
        return false;
    }
    const uint64_t n_merged = rd_u64(outbuf.data(), 0);
    out.plan_file_bytes = rd_u64(outbuf.data(), 8);
    out.plan_host_bytes = rd_u64(outbuf.data(), 16);
    out.counted = rd_u64(outbuf.data(), 24);
    out.keep_page_cache = rd_u64(outbuf.data(), 32) != 0;
    out.items.clear();
    out.items.reserve((size_t) n_merged);
    out.span_addrs.clear();
    out.ready_addrs.clear();
    for (uint64_t i = 0; i < n_merged; ++i) {
        const uint8_t* r = outbuf.data() + 40 + (size_t) i * M210_ITEM_SZ;
        out.items.push_back(unpack_item(r));
        out.span_addrs.push_back(rd_u64(r, 88));
        out.ready_addrs.push_back(rd_u64(r, 96));
    }
    return true;
}

uint64_t call_count() { return g_m210_calls.load(std::memory_order_relaxed); }

}  // namespace basalt::core::m210

#else
namespace basalt::core::m210 {
bool blood_plan_enabled() { return false; }
bool blood_plan_load(const std::vector<LoadItem>&, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t,
                     uint64_t, BloodPlan&, std::string& err) {
    err = "BLOOD_M210_BLOOD_PLAN=1 but this build has no blood_m193.dll";
    return false;
}
uint64_t call_count() { return 0; }
}  // namespace basalt::core::m210
#endif