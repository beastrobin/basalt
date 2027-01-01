#pragma once
// M213: the Loader::run CPU-only task planning - the staging mirror (which host ranges are runs of
// whole device reads and share their staging), the piece split (each item into kChunk pieces,
// kChunk/4 for a converted range), the card ordering (a stable sort of the device reads by card
// rank: the main card first, then the others by ordinal, plan order within a card), the ready
// ownership (the completion handles a file-to-host read's pieces count down) and the two rounds -
// in pure Blood (m213_task_plan) under BLOOD_M213_TASK_PLAN=1, or the stock C++ planning (the same
// decisions Loader::run always made) by default. C keeps the CUDA / pinned transfer, the staging
// buffers and the actual reads; it hands the merged item queue + main_card + the chunk constants to
// the planner and consumes the task queue back.
#include "basalt/core/loader.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::m213 {

/// True when BLOOD_M213_TASK_PLAN=1. Default off keeps the stock C++ task planning.
bool blood_task_enabled();

/// One task: a piece of an item's file bytes (or a memory copy's source range).
struct TaskFlat {
    uint32_t item = 0;   // index into the item queue
    uint64_t off = 0;
    uint64_t len = 0;
};
/// A staging mirror: a host range that is a run of whole device reads shares their staging.
struct MirrorFlat {
    uint8_t* dst = nullptr;   // the shared host staging destination (null: not mirrored)
    uint64_t item = 0;        // the item whose host range mirrors this one
};

/// The task plan: the two rounds (round 0 = the device reads with the host reads that follow them,
/// round 1 = the memory copies whose sources those reads fill), the staging piece sizes, the ready
/// completion counts and the mirror.
struct BloodTaskPlan {
    std::vector<TaskFlat> round0;
    std::vector<TaskFlat> round1;
    uint64_t piece = 0;           // the largest staging piece
    uint64_t out_piece = 0;       // the largest converted destination piece (0: no conversion)
    uint64_t device_bytes = 0;    // the bytes the device reads land
    uint64_t early_ram = 0;       // the first host read that may run beside the card reads
    uint64_t last_card_item = 0;  // the plan's last card read
    uint64_t n_workers = 0;
    uint64_t device_tasks = 0;    // round 0's size before the host reads were appended
    std::vector<std::pair<uint64_t, uint64_t>> ready;   // (ready handle address, its piece count)
    std::vector<MirrorFlat> mirror;                     // per item
};

/// The stock C++ task planning (the decisions Loader::run always made): mirrors + piece split +
/// card-ordered stable sort + ready ownership + the two rounds.
void stock_task_plan(const std::vector<LoadItem>& items, int main_card, uint64_t kchunk,
                     uint64_t kalign, uint64_t threads, BloodTaskPlan& out);

/// The pure Blood task planning (m213_task_plan). False + err if the DLL is missing.
bool blood_task_plan(const std::vector<LoadItem>& items, int main_card, uint64_t kchunk,
                     uint64_t kalign, uint64_t threads, uint64_t n_files, BloodTaskPlan& out,
                     std::string& err);

/// How many times each planner ran - proof of which one did the work.
uint64_t blood_call_count();
uint64_t stock_call_count();

}  // namespace basalt::core::m213