// M315: Blood-backed direct VRAM/SSD expert load / copy scheduling. ExpertTier::direct_dispatch +
// ExpertTier::fetch_direct_ssd (src/core/expert_tier_direct.cpp) and the slot-selection scan of
// ExpertTier::oldest_slot (src/core/expert_tier_fetch.cpp) order and size the direct SSD load of a layer's
// looked-up experts into the bounded staging ring. That HOST decision is pure integer arithmetic, computed in
// Blood (blood_m193.dll, m315_direct_load_schedule): rows-descending stable ordering, gpu-first stable
// partition, kStageSlots staging-ring cap with overflow into the idle prompt banks, stage_head_ round-robin,
// skip = off % align / padded = ceil(span/align)*align / fits, the admission margin (no_slot ||
// admit_uses&&!again || old>=0&&margin>0&&vram_by_use&&looks[e]<looks[old]+margin), duplicate-in-batch slot
// reuse, and the oldest_slot scan/take (busy skip, slot_cap>=need, owner, same-size, ram_cls max_out_cap,
// empty-first tightest-fit, look_score, tie-break empty/cap/looks/stamp/cap, vram_by_use skips a slot stamped
// this tick). C keeps the device halves: the vmm host allocation, cudaHostAlloc, cudaEventSynchronize /
// cudaEventCreateWithFlags, reads_.start/.wait, blob_off_at / slot_ptr device pointers, the cudaMemsetAsync /
// cudaMemcpyAsync copies, owner_/busy_/stamp_/logical_owner_/logical_res_/dispatch_changes_/direct_pending_/
// blobs_/mapped_reads_ mutation and the tick_ clock.
//
// Opt-in: BLOOD_M315_DIRECT_LOAD=1 (compile macro AND runtime env, both exactly 1; default dark). A Blood
// error, a native trap inside the DLL, or a missing DLL fails closed to the stock arithmetic. The first-use
// DLL load is synchronized (std::call_once) and typed.
#pragma once

#include <cstdint>
#include <vector>

namespace basalt::core::m315 {

struct FetchOrder {
    uint64_t expert = 0;
    uint64_t vslot = ~0ull;   // ~0 = none
    uint64_t no_slot = 1;
    uint64_t ss = 0;          // staging-ring slot
    uint64_t skip = 0;
    uint64_t padded = 0;
    uint64_t fits = 0;
    uint64_t admission = 0;   // 0 = staged CPU read, 1 = direct device slot
    uint64_t dup = ~0ull;     // ~0 = none; else the earlier order index reused
    uint64_t overflow = 0;
};

struct Result {
    bool ok = false;
    uint64_t code = 0;
    uint64_t n_ord = 0;
    uint64_t started = 0;
    uint64_t stage_head_next = 0;
    uint64_t n_disp = 0;      // direct_dispatch staged count
    std::vector<FetchOrder> orders;
};

// One lookup expert's inputs.
struct LookupExpert {
    uint64_t expert = 0;     // model-expert index
    uint64_t dropped = 0;
    uint64_t dev = 0;
    uint64_t peer = 0;
    uint64_t again = 0;
    uint64_t gpu_hit = 0;    // logical_res_ >= 0
    uint64_t rows = 0;       // use[i].nt (else start[i+1]-start[i], else 1)
};

// One model expert's per-(layer,expert) fields (looks_/stamp_/blob_bytes_at/blob_off_at at base+e).
struct ModelExpert {
    uint64_t looks = 0;
    uint64_t stamp = 0;
    uint64_t blob_bytes = 0;
    uint64_t blob_off = 0;
};

// One slot's fields. owner is a model-expert index (~0 = empty). Base slots come first (live_n of them,
// absolute [base_lo..)), then ext slots (ext_live_n of them, absolute [base_slots+ext_lo..)).
struct Slot {
    uint64_t owner = ~0ull;
    uint64_t busy = 0;
    uint64_t slot_cap = 0;
};

struct Inputs {
    uint64_t k = 0;
    uint64_t k_stage_slots = 0;
    uint64_t admit_margin = 0;
    uint64_t prompt_admit_margin = 0;
    uint64_t retained = 0;
    uint64_t admit_uses = 0;
    uint64_t vram_by_use = 0;
    uint64_t tick = 0;
    uint64_t stage_head = 0;
    uint64_t base_slots = 0;
    uint64_t align = 0;
    uint64_t range_offset = 0;
    uint64_t range_bytes = 0;
    uint64_t base_lo = 0;
    uint64_t live_n = 0;
    uint64_t ext_lo = 0;
    uint64_t ext_live_n = 0;
    uint64_t n_expert = 0;
    uint64_t disposable_ties = 0;
    uint64_t ram_cls = 0;
    uint64_t max_out_cap = 0;
    uint64_t same_size_base = 0;
    uint64_t ext_per_layer = 0;
    uint64_t homes_main = 0;
    uint64_t prompt_hits_present = 0;
    std::vector<LookupExpert> lookup;   // k entries
    std::vector<ModelExpert> model;     // n_expert entries
    std::vector<Slot> slots;            // live_n + ext_live_n entries
};

bool direct_load_schedule(const Inputs& in, Result& r);

// Runtime opt-in gate: reads BLOOD_M315_DIRECT_LOAD on every call (not a one-shot static).
bool blood_enabled();

// Success-only counter: incremented only when the Blood decision was consumed (ok).
std::uint64_t m315_calls();

}  // namespace basalt::core::m315