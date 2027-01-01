// M323: Blood-backed Loader::run task acquisition dispatch (RAM-first policy). The pure-integer host
// state of how Loader::run hands the M213-planned tasks to its workers (src/core/loader.cpp the take /
// take_ram lambdas :831-844): which task each worker takes next. Distinct from m213 (the task plan /
// staging mirror), m216 (the dispatch), M319 (the read trajectory), M320 (the file open / handle-cache
// lifecycle), M321 (the staging-buffer ownership) and M322 (the FileReads consumer mark movement).
//
// Opt-in: BLOOD_M323_LOADER_TASK_DISPATCH=1 (compile macro AND runtime env, both exactly 1; default
// dark). A Blood error, a native trap inside the DLL, or a missing DLL fails closed to the stock
// dispatch. The bridge is synchronized, typed, app-directory scoped and registers Blood threads.
#pragma once

#include <cstdint>

namespace basalt::core::m323 {

enum class Status { Ok, Disabled, Unsupported, DllFail, ThreadFail, Trap, BloodErr, BadPlan, Exc };
Status last_status();

// v2 ABI validates explicit input/output version and fixed extents.
// One worker's next-task dispatch decision. path: 0 = queue_fetch (next.fetch_add, no RAM-first),
// 1 = ram_early (a RAM-first worker takes an early RAM task while device tasks remain), 2 =
// device_task_or_ram (a device task while they remain, then RAM). ram_first_worker / device_round /
// device_tasks_remain are the flags the dispatch used.
struct TaskDispatchPlan {
    bool ok = false;
    uint64_t code = 0;
    uint64_t path = 0;
    uint64_t ram_first_worker = 0;
    uint64_t device_round = 0;
    uint64_t device_tasks_remain = 0;
};

// Resolve one worker's next-task dispatch given (wi, n_workers, kRamFirst, device_tasks,
// is_device_round, next_load).
bool loader_task_dispatch_plan(uint64_t wi, uint64_t n_workers, uint64_t k_ram_first, uint64_t device_tasks,
                               bool is_device_round, uint64_t next_load, TaskDispatchPlan& p);

// Runtime opt-in gate: reads BLOOD_M323_LOADER_TASK_DISPATCH on every call (not a one-shot static).
bool blood_enabled();

// Success-only counter: incremented only when the Blood plan was consumed (ok).
std::uint64_t m323_calls();

}  // namespace basalt::core::m323