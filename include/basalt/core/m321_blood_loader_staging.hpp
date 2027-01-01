// M321: Blood-backed Loader staging-buffer ownership lifecycle. The pure-integer host state of the
// Loader's file-read staging memory (src/core/loader.cpp Loader::Impl::staging :437-482, free_staging
// :391, free_out_staging :426, alloc :410): whether staging is pinned, whether it is already sized,
// whether a re-plan frees the whole staging or only the conversion buffers (keeping raw intact), the
// grown capacities / worker count and the pinned-to-pageable fallback. Distinct from M315 (the direct
// expert load / copy scheduling), M318 (FileReads::read_direct), M319 (the read trajectory), M320 (the
// file open / handle-cache lifecycle) and m213 (the task plan / staging mirror).
//
// Opt-in: BLOOD_M321_LOADER_STAGING=1 (compile macro AND runtime env, both exactly 1; default dark). A
// Blood error, a native trap inside the DLL, or a missing DLL fails closed to the stock staging. The
// bridge is synchronized, typed, app-directory scoped and registers Blood threads.
#pragma once

#include <cstdint>

namespace basalt::core::m321 {

enum class Status { Ok, Disabled, Unsupported, DllFail, ThreadFail, Trap, BloodErr, BadPlan, Exc };
Status last_status();

// One staging request's resolved decision. try_pinned: the pinned kind to use. already_sized: the
// existing staging serves the request (nothing to free or grow). free_mode: 0 = none, 1 = conversion-only
// (free_out_staging, keep raw), 2 = whole (free_staging). want_cap / want_out / want_workers: the grown
// post-free capacities / worker count, from the pre-free state (ABI v2). raw_cap: each raw slot's bytes (want_cap + 2*kAlign).
struct StagingPlan {
    bool ok = false;
    uint64_t code = 0;
    uint64_t try_pinned = 0;
    uint64_t already_sized = 0;
    uint64_t free_mode = 0;
    uint64_t want_cap = 0;
    uint64_t want_out = 0;
    uint64_t want_workers = 0;
    uint64_t raw_cap = 0;
};

// Resolve one staging request's decision given the current staging state (pinned / pinned_unavailable /
// cap / out_cap / workers) and the request (n / piece / out_piece / want_pinned).
bool loader_staging_plan(uint64_t n, uint64_t piece, uint64_t out_piece, bool want_pinned, bool pinned,
                         bool pinned_unavailable, uint64_t cap, uint64_t out_cap, uint64_t workers,
                         StagingPlan& p);

// Runtime opt-in gate: reads BLOOD_M321_LOADER_STAGING on every call (not a one-shot static).
bool blood_enabled();

// Success-only counter: incremented only when the Blood plan was consumed (ok).
std::uint64_t m321_calls();

}  // namespace basalt::core::m321