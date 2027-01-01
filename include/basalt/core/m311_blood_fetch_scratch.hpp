// M311: Blood-backed expert-tier fetch-scratch bank planning. ExpertTier::open_fetch_scratch
// (src/core/expert_tier_promo_stage.cpp) sizes the double-buffered fetch scratch banks from the current free
// VRAM: headroom (after_reclaim ? 64 MiB : 192 MiB), keep = free_floor + headroom, avail = free_b - keep,
// want_bank = (fetch_scratch * max_blob) & ~255, min_bank = min(want_bank, 4 * max_blob), and the
// banks / bank_bytes choice (2 banks at want_bank when avail >= 2*want_bank; 2 banks at (avail/2)&~255 when
// admit_uses==0 and avail >= 2*min_bank; 1 bank at want_bank when avail >= want_bank; 1 bank at avail&~255
// when avail >= min_bank; else an early return). That HOST decision is pure integer arithmetic, computed in
// Blood (blood_m193.dll, m311_fetch_scratch_plan_v2). The CUDA parts (the core::device_memory free query,
// cudaEventCreateWithFlags, cudaMalloc, cudaGetLastError, cudaEventDestroy, cudaEventSynchronize, cudaFree,
// cudaStreamSynchronize, cudaFreeHost) stay in C.
//
// Opt-in: BLOOD_M311_FETCH_SCRATCH=1 (runtime env, read on every call so OFF/ON can be compared in one
// process; a compile-time BLOOD_M311_FETCH_SCRATCH macro absent or 0 also compiles the stock path). A Blood
// error (non-zero status), a native trap inside the DLL, or a missing DLL fails closed to the stock path.
// The first-use DLL load is synchronized (std::call_once) and typed.
#pragma once

#include <cstdint>

namespace basalt::core::m311 {

enum class Status { Ok, Disabled, DllFail, ThreadFail, Trap, Exc, BloodErr, Unsupported, Truncated, BadPlan };
Status last_status();

struct Result {
    bool ok = false;
    uint64_t code = 1;         // 0 = plan banks, 1 = early return (no banks)
    uint64_t headroom = 0;     // after_reclaim ? 64 MiB : 192 MiB
    uint64_t keep = 0;         // free_floor + headroom
    uint64_t avail = 0;        // free_b - keep
    uint64_t want_bank = 0;    // (fetch_scratch * max_blob) & ~255
    uint64_t min_bank = 0;     // min(want_bank, 4 * max_blob)
    uint64_t banks = 0;        // 1 or 2
    uint64_t bank_bytes = 0;
    uint64_t total_alloc = 0;  // banks * bank_bytes
};

// The fetch-scratch bank host decision. free_b is the current free device memory (the caller's
// core::device_memory query). fetch_scratch is the configured bank count (s_.fetch_scratch),
// max_blob is fetch_scratch_max_blob_, admit_uses is s_.admit_uses.
bool fetch_scratch_plan(uint64_t free_b, uint64_t free_floor, bool after_reclaim,
                        uint64_t fetch_scratch, uint64_t max_blob, uint64_t admit_uses,
                        bool direct_vram_ssd, bool diag_tier_frozen, uint64_t cover,
                        bool reads_open, bool fetch_spill_hits, Result& r);

// Runtime opt-in gate: reads BLOOD_M311_FETCH_SCRATCH on every call (not a one-shot static).
bool blood_enabled();

// Success-only counter: incremented only when the Blood decision was consumed (ok).
std::uint64_t m311_calls();

}  // namespace basalt::core::m311