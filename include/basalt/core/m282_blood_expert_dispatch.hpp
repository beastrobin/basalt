#pragma once
// M282: the Qwen4exp decode expert-dispatch host launch planning / selection / queue in pure Blood
// (blood_m193.dll m282_expert_dispatch), consumed by the stock decode/expert_dispatch.cpp
// expert_pool_dispatch_multi under BLOOD_M282_EXPERT_DISPATCH=1. Blood plans the host decisions from the
// explicit current state; C keeps the device pointers (the cache_base + slot * cache_blob VRAM blob, the
// device_alias PCIe arena), the job map (job_of / jobs_multi), the CPU activation quant, the peer GPU
// launch and the grouped kernels.
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::m282 {

/// True when BLOOD_M282_EXPERT_DISPATCH=1. Default off keeps the stock C++ dispatch.
bool blood_expert_dispatch_enabled();
bool dll_ok();   // M284: the blood_m193.dll health (the consumer gates each blood decision on status Ok, which subsumes the dll load)

/// mode 2: the distinct experts in routing order (first_of[i] = the first occurrence of ids[i]).
struct DistinctFirstM {
    uint64_t nd = 0;
    uint64_t first_of[2560] = {0};
    uint64_t distinct[2560] = {0};
};
DistinctFirstM blood_distinct_first(const int32_t* ids, uint64_t n);

/// mode 1: the bus selection (the copyable experts with the most rows go over the bus).
struct BusByRowsM { uint64_t used = 0; uint64_t to_bus[2560] = {0}; };
BusByRowsM blood_bus_by_rows(const int64_t* rows, const uint64_t* copyable, uint64_t nm, uint64_t cpu_us,
                             uint64_t bus_us, bool all_bus, uint64_t group_rows, uint64_t groups_cap);

/// mode 0: the per-entry kind (-1 CPU / 0 VRAM / 1 PCIe / 2 peer GPU).
struct KindPlanM { uint64_t kind[2560] = {0}; };
KindPlanM blood_kind_plan(const int32_t* ids, uint64_t n, uint64_t nd, const int64_t* host_res_slot,
                          const uint64_t* peer_has, const uint64_t* distinct, const uint64_t* first_of,
                          const uint64_t* to_bus, bool peer_ok);

/// mode 3: the VRAM groups + the PCIe fetch queue + the per-entry dst / tok + the counts.
struct GroupPlanM {
    bool ok = false;   // M288: false on a Blood failure (the zeroed plan is the safe fallback), true on a real blood plan.
    uint64_t groups = 0, entries = 0, fetches = 0;
    uint64_t group_start[2560] = {0};   // the VRAM group start entries.
    uint64_t entry_dst[2560] = {0}, entry_tok[2560] = {0};   // the per-entry dst / tok (VRAM groups).
    uint64_t fetch_i0[2560] = {0}, fetch_part[2560] = {0};   // the PCIe fetch queue.
};
GroupPlanM blood_group_plan(const int32_t* ids, uint64_t n, uint64_t k, uint64_t nd, uint64_t group_max,
                            const uint64_t* distinct, const uint64_t* first_of, const int64_t* kind,
                            const int64_t* slot, const uint64_t* to_bus);

/// How many times the Blood expert-dispatch policy ran.
uint64_t call_count();

// M284: the typed run status - a zero-default blood_ result is NOT necessarily a valid plan: DllFail
// (the dll did not load), BloodErr (the blood plan returned rc!=0), Truncated (the output buffer is too
// short for the mode), or Exc (the dispatch threw). Only Ok means the blood plan is real. The consumer
// runs the Blood path only on Ok and falls back to the stock C++ dispatch on an infra failure (a garbage
// nd=0 distinct / an all-VRAM kind / an empty group plan).
// M288 v2 sync: CapReject - the group plan's request / blood count exceeded M282_CAP (2560) and the plan was
// REJECTED (the zeroed plan, ok = false); distinct from the infra failures above.
enum class M282Status { Ok = 0, DllFail = 1, BloodErr = 2, Truncated = 3, Exc = 4, CapReject = 5 };
M282Status m282_last_status();   // the status of the most recent m282 dispatch on this thread
// M284 test seam: a direct run with caller-controlled in/out/expect_out, exposing the typed status.
bool run_raw(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err, size_t expect_out = 0);

}  // namespace basalt::core::m282
