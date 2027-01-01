#pragma once
// M216: the Loader::run host worker dispatch / readiness scheduling decisions in pure Blood
// (blood_m193.dll m216_dispatch), consumed by the stock Loader::run under BLOOD_M216_DISPATCH=1. The
// Blood schedule is the static per-worker task deal (which task indices each worker processes, in
// order), the device-first round-0 ordering (the cards' share before RAM), the early-RAM workers
// (the last kRamFirst of a pool at least 2*kRamFirst read the RAM queued before the last card read
// from the start), the round-robin deal, the worker pool size per round, the early_end boundary and
// the ready grouping (which tasks count down each completion handle). C keeps the native OS read /
// pinned / GPU copy per task and the dynamic countdown / progress labels; it hands the task plan to
// Blood and runs its worker threads over the returned schedule.
#include "basalt/core/loader.hpp"
#include "basalt/core/m213_blood_task.hpp"   // TaskFlat

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core::m216 {

/// True when BLOOD_M216_DISPATCH=1. Default off keeps the stock dynamic take() dispatch.
bool blood_dispatch_enabled();

/// The static dispatch schedule: per round, the worker pool size and each worker's task-index
/// sequence; the early_end boundary; and the ready grouping (a completion handle address and the
/// global task indices - round 0 then round 1 - that count it down).
struct DispatchSchedule {
    struct RoundSchedule {
        uint64_t n_workers = 0;
        std::vector<std::vector<uint64_t>> worker_tasks;   // worker_tasks[wi]: the task indices wi processes, in order
    };
    RoundSchedule round0;
    RoundSchedule round1;
    uint64_t early_end = 0;
    std::vector<std::pair<uint64_t, std::vector<uint64_t>>> ready_groups;   // (ready handle address, global task indices)
};

/// Run the Blood dispatch schedule over the task plan (round0 / round1 pieces, the device_tasks /
/// early_ram boundary, the worker pool size and kRamFirst) and the item queue (for the ready
/// addresses). False + err if the DLL is missing.
bool blood_dispatch(const std::vector<LoadItem>& items,
                    const std::vector<m213::TaskFlat>& round0,
                    const std::vector<m213::TaskFlat>& round1,
                    uint64_t device_tasks, uint64_t early_ram, uint64_t n_workers, uint64_t kramfirst,
                    DispatchSchedule& out, std::string& err);

/// How many times the Blood dispatch ran.
uint64_t call_count();

}  // namespace basalt::core::m216