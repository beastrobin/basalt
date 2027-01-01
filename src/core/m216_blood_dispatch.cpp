// src/core/m216_blood_dispatch.cpp - the M216 dispatch-schedule Blood ABI bridge. Loads
// blood_m193.dll once, packs the item queue (for the ready addresses) + the round-0 / round-1 task
// pieces + the device_tasks / early_ram / worker-pool / kRamFirst inputs into the flat input the
// pure Blood m216_dispatch export expects, and hands the static per-worker dispatch schedule + the
// early_end boundary + the ready grouping back. The stock Loader::run runs its worker threads over
// the schedule under BLOOD_M216_DISPATCH=1; a missing DLL is fatal (fail closed).
#include "basalt/core/m216_blood_dispatch.hpp"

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

using namespace basalt::core;

namespace {
const uint64_t M216_ITEM_SZ = 104;
const uint64_t M216_TASK_SZ = 24;

void wr_u64(uint8_t* b, size_t off, uint64_t v) { memcpy(b + off, &v, 8); }
uint64_t rd_u64(const uint8_t* b, size_t off) { uint64_t v = 0; memcpy(&v, b + off, 8); return v; }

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
void pack_task(uint8_t* r, const m213::TaskFlat& t) {
    wr_u64(r, 0, t.item);
    wr_u64(r, 8, t.off);
    wr_u64(r, 16, t.len);
}

std::atomic<uint64_t> g_m216_calls{0};
#ifdef _WIN32
typedef uint64_t (*M216Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
M216Fn g_m216 = nullptr;
bool g_m216_tried = false;
bool m216_load(std::string& err) {
    if (g_m216 != nullptr) return true;
    if (g_m216_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_m216_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_M216_DISPATCH=1 but blood_m193.dll did not load"; return false; }
    g_m216 = (M216Fn) GetProcAddress(h, "m216_dispatch");
    if (g_m216 == nullptr) { err = "blood_m193.dll is missing m216_dispatch"; return false; }
    return true;
}
#endif
}  // namespace

namespace basalt::core::m216 {

bool blood_dispatch_enabled() {
    const char* e = std::getenv("BLOOD_M216_DISPATCH");
    return e != nullptr && std::string(e) == "1";
}
uint64_t call_count() { return g_m216_calls.load(std::memory_order_relaxed); }

bool blood_dispatch(const std::vector<LoadItem>& items, const std::vector<m213::TaskFlat>& round0,
                    const std::vector<m213::TaskFlat>& round1, uint64_t device_tasks, uint64_t early_ram,
                    uint64_t n_workers, uint64_t kramfirst, DispatchSchedule& out, std::string& err) {
#ifdef _WIN32
    if (!m216_load(err)) return false;
    const uint64_t n_round0 = round0.size(), n_round1 = round1.size();
    const size_t in_sz = 56 + items.size() * M216_ITEM_SZ + (n_round0 + n_round1) * M216_TASK_SZ;
    std::vector<uint8_t> in(in_sz, 0);
    wr_u64(in.data(), 0, items.size());
    wr_u64(in.data(), 8, n_round0);
    wr_u64(in.data(), 16, n_round1);
    wr_u64(in.data(), 24, device_tasks);
    wr_u64(in.data(), 32, early_ram);
    wr_u64(in.data(), 40, n_workers);
    wr_u64(in.data(), 48, kramfirst);
    const uint64_t r0_base = 56, r1_base = r0_base + items.size() * M216_ITEM_SZ;
    for (size_t i = 0; i < items.size(); ++i) pack_item(in.data() + r0_base + i * M216_ITEM_SZ, items[i]);
    for (size_t i = 0; i < n_round0; ++i) pack_task(in.data() + r1_base + i * M216_TASK_SZ, round0[i]);
    for (size_t i = 0; i < n_round1; ++i) pack_task(in.data() + r1_base + n_round0 * M216_TASK_SZ + i * M216_TASK_SZ, round1[i]);

    // the schedule: each worker's task sequence + the ready groups; size generously (every task lands
    // in exactly one worker's sequence per round).
    const size_t out_sz = 32 + (n_round0 + n_round1 + 2 * (n_workers + 1)) * 8 +
                         (n_round0 + n_round1) * 8 + items.size() * 24 + 64;
    std::vector<uint8_t> outbuf(out_sz, 0);
    std::vector<uint8_t> errbuf(512, 0);
    g_m216_calls.fetch_add(1, std::memory_order_relaxed);
    const uint64_t rc = g_m216(in.data(), in.size(), outbuf.data(), outbuf.size(), errbuf.data(), errbuf.size());
    if (rc != 0) {
        err = std::string((char*) errbuf.data());
        if (err.empty()) err = "Blood dispatch failed";
        return false;
    }
    out = DispatchSchedule{};
    out.round0.n_workers = rd_u64(outbuf.data(), 0);
    out.round1.n_workers = rd_u64(outbuf.data(), 8);
    out.early_end = rd_u64(outbuf.data(), 16);
    const uint64_t n_ready = rd_u64(outbuf.data(), 24);
    uint64_t p = 32;
    out.round0.worker_tasks.assign(out.round0.n_workers, {});
    for (uint64_t wi = 0; wi < out.round0.n_workers; ++wi) {
        const uint64_t cnt = rd_u64(outbuf.data(), p); p += 8;
        out.round0.worker_tasks[wi].resize(cnt);
        for (uint64_t k = 0; k < cnt; ++k) { out.round0.worker_tasks[wi][k] = rd_u64(outbuf.data(), p); p += 8; }
    }
    out.round1.worker_tasks.assign(out.round1.n_workers, {});
    for (uint64_t wi = 0; wi < out.round1.n_workers; ++wi) {
        const uint64_t cnt = rd_u64(outbuf.data(), p); p += 8;
        out.round1.worker_tasks[wi].resize(cnt);
        for (uint64_t k = 0; k < cnt; ++k) { out.round1.worker_tasks[wi][k] = rd_u64(outbuf.data(), p); p += 8; }
    }
    out.ready_groups.reserve(n_ready);
    for (uint64_t g = 0; g < n_ready; ++g) {
        const uint64_t addr = rd_u64(outbuf.data(), p); p += 8;
        const uint64_t cnt = rd_u64(outbuf.data(), p); p += 8;
        std::vector<uint64_t> tasks(cnt);
        for (uint64_t k = 0; k < cnt; ++k) { tasks[k] = rd_u64(outbuf.data(), p); p += 8; }
        out.ready_groups.emplace_back(addr, std::move(tasks));
    }
    return true;
#else
    (void) items; (void) round0; (void) round1; (void) device_tasks; (void) early_ram;
    (void) n_workers; (void) kramfirst;
    err = "BLOOD_M216_DISPATCH=1 but this build has no blood_m193.dll";
    return false;
#endif
}

}  // namespace basalt::core::m216