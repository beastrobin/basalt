// blood-engine/m193-lib/m323_loader_task_dispatch_harness.cpp - M323 CPU-only differential acceptance harness.
//
// Pairs the pure Blood m323_loader_task_dispatch_plan_v2 export (via the
// src/core/m323_blood_loader_task_dispatch.cpp bridge) against the stock Loader::run task acquisition
// dispatch (src/core/loader.cpp the take lambda :838-844) replicated inline: the RAM-first policy
// deciding which task each worker takes next (queue_fetch / ram_early / device_task_or_ram), with the
// RAM-first worker boundary (the last kRamFirst of a pool at least twice that) and the device-round /
// device-tasks-remain gates.
//
// CPU-only: no GPU / vmm / model load. The DLL is loaded at runtime from the harness's own directory.
#include "basalt/core/m323_blood_loader_task_dispatch.hpp"

#include <cstdio>
#include <cstdlib>

using namespace basalt::core::m323;

namespace {

int g_bad = 0;
int g_calls = 0;
constexpr uint64_t kRamFirst = 3;

// The stock take-lambda dispatch decision (loader.cpp :838-844), replicated.
struct StockDispatch { uint64_t path; uint64_t ram_first_worker; uint64_t device_round; uint64_t device_tasks_remain; };
StockDispatch stock_dispatch(uint64_t wi, uint64_t n_workers, uint64_t device_tasks, bool is_device_round,
                             uint64_t next_load) {
    StockDispatch s;
    const uint64_t dr = is_device_round ? 1 : 0;
    s.device_round = (dr && device_tasks > 0) ? 1 : 0;
    s.ram_first_worker = (n_workers >= 2 * kRamFirst && wi >= n_workers - kRamFirst) ? 1 : 0;
    s.device_tasks_remain = (next_load < device_tasks) ? 1 : 0;
    s.path = s.device_round == 0 ? 0 : ((s.ram_first_worker && s.device_tasks_remain) ? 1 : 2);
    return s;
}

void check(const char* name, uint64_t wi, uint64_t n_workers, uint64_t device_tasks, bool is_device_round,
           uint64_t next_load) {
    const StockDispatch s = stock_dispatch(wi, n_workers, device_tasks, is_device_round, next_load);
    TaskDispatchPlan p;
    const bool ok = loader_task_dispatch_plan(wi, n_workers, kRamFirst, device_tasks, is_device_round,
                                              next_load, p);
    if (!ok) {
        std::printf("  [%s] FAIL bridge refused (status=%d)\n", name, (int)last_status());
        ++g_bad; return;
    }
    ++g_calls;
    const bool match = p.path == s.path && p.ram_first_worker == s.ram_first_worker &&
                       p.device_round == s.device_round && p.device_tasks_remain == s.device_tasks_remain &&
                       p.code == 0;
    if (!match) {
        std::printf("  [%s] FAIL mismatch path=%llu rfw=%llu dr=%llu dtr=%llu (stock path=%llu rfw=%llu "
                    "dr=%llu dtr=%llu)\n", name, (unsigned long long)p.path,
                    (unsigned long long)p.ram_first_worker, (unsigned long long)p.device_round,
                    (unsigned long long)p.device_tasks_remain, (unsigned long long)s.path,
                    (unsigned long long)s.ram_first_worker, (unsigned long long)s.device_round,
                    (unsigned long long)s.device_tasks_remain);
        ++g_bad; return;
    }
    std::printf("  [%s] ok path=%llu rfw=%llu dr=%llu dtr=%llu\n", name, (unsigned long long)p.path,
                (unsigned long long)p.ram_first_worker, (unsigned long long)p.device_round,
                (unsigned long long)p.device_tasks_remain);
}

}  // namespace

int main() {
    putenv("BLOOD_M323_LOADER_TASK_DISPATCH=1");
    std::printf("M323 Loader::run task acquisition dispatch harness (CPU-only, blood bridge vs stock "
                "take-lambda RAM-first policy)\n");

    // Not the device round / no device tasks -> queue_fetch (path 0).
    check("queue_fetch_non_device_round", 0, 6, 10, false, 0);
    check("queue_fetch_no_device_tasks", 5, 6, 0, true, 0);
    // A RAM-first worker (last kRamFirst of a pool >= 2*kRamFirst) while device tasks remain -> ram_early (path 1).
    check("ram_early", 5, 6, 10, true, 0);
    check("ram_early_boundary_wi3", 3, 6, 10, true, 4);
    // A non-RAM-first worker, or a RAM-first worker with no device tasks remain -> device_task_or_ram (path 2).
    check("device_task_non_ram_first", 0, 6, 10, true, 0);
    check("ram_first_no_remain", 5, 6, 10, true, 10);
    check("pool_too_small_no_ram_first", 3, 4, 10, true, 0);
    check("device_task_after_partial", 1, 6, 10, true, 6);

    // The runtime gate: OFF / ON / ZERO in one process.
    putenv("BLOOD_M323_LOADER_TASK_DISPATCH=0");
    TaskDispatchPlan poff;
    const bool off_ok = loader_task_dispatch_plan(5, 6, kRamFirst, 10, true, 0, poff);
    putenv("BLOOD_M323_LOADER_TASK_DISPATCH=");
    TaskDispatchPlan pzero;
    const bool zero_ok = loader_task_dispatch_plan(5, 6, kRamFirst, 10, true, 0, pzero);
    putenv("BLOOD_M323_LOADER_TASK_DISPATCH=1");
    const int gate_off = off_ok ? 0 : 1;
    const int gate_zero = zero_ok ? 0 : 1;
    std::printf("  [runtime_gate] off=%d on=%d zero=%d (1 = bridge refused -> stock)\n", gate_off, 0, gate_zero);
    if (gate_off != 1 || gate_zero != 1) { std::printf("  [runtime_gate] FAIL\n"); ++g_bad; }

    std::printf("M323 blood calls (success-only consumed): %d\n", g_calls);
    if (g_bad) { std::printf("M323_LOADER_TASK_DISPATCH_HARNESS_FAIL %d bad\n", g_bad); return 1; }
    std::printf("M323_LOADER_TASK_DISPATCH_HARNESS_OK 9 cases, 0 bad\n");
    return 0;
}