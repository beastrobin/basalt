#pragma once
// M210: the LoadPlan host planning decisions in pure Blood (blood_m193.dll m210_plan_load),
// consumed by the stock Loader::run under BLOOD_M210_BLOOD_PLAN=1. The Blood plan does the read
// queue / range planning (LoadPlan::add's adjacent merge), the per-item validation the stock run
// does before any CUDA (host/dev destination exclusivity, a device source copied as is, the file
// index, whole-element conversion ranges), the plan byte totals (plan_file_bytes / plan_host_bytes
// / counted) and the host-memory admission (should_keep_page_cache: the OS page cache vs O_DIRECT).
// C keeps only the platform memory queries (host_available_memory / ram_usable / cgroup), the
// CUDA / pinned transfer, the staging mirror and the actual weight reads; it passes the memory
// inputs to Blood and consumes the planned queue back.
#include "basalt/core/loader.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::m210 {

/// True when BLOOD_M210_BLOOD_PLAN=1. Default off keeps the stock C++ planning unchanged.
bool blood_plan_enabled();

/// The Blood load plan: the merged read queue + the plan byte totals + the page-cache admission.
struct BloodPlan {
    std::vector<LoadItem> items;   // the adjacent-merge planned queue (LoadPlan::add's merge)
    // the merged items' span / ready completion addresses (parallel to `items`); the caller maps
    // them back to the raw queue's shared_ptr handles, which the flat plan carries as addresses.
    std::vector<uint64_t> span_addrs;
    std::vector<uint64_t> ready_addrs;
    uint64_t plan_file_bytes = 0;
    uint64_t plan_host_bytes = 0;
    uint64_t counted = 0;
    bool keep_page_cache = false;  // should_keep_page_cache: OS page cache (false: O_DIRECT)
};

/// Run the Blood planning over `items` (the raw / add-merged queue) over `n_files` files, with the
/// host-memory inputs `avail_mem` (ram_usable hm), `avail_ram` (ram_usable physical), `cg_lim`
/// (cgroup limit) and the page-cache constants. False + err on a Blood validation error (an item
/// needs one destination / a device source copied as is / an item names no file / a converted range
/// is not whole elements); the caller fails closed.
bool blood_plan_load(const std::vector<LoadItem>& items, uint64_t n_files, uint64_t avail_mem,
                     uint64_t avail_ram, uint64_t cg_lim, uint64_t kmin, uint64_t kmargin,
                     BloodPlan& out, std::string& err);

/// How many times the Blood planning has run - proof that it, not the stock C++ planning, did the work.
uint64_t call_count();

}  // namespace basalt::core::m210