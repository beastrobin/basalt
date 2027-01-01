// M309: Blood-backed expert-cache elastic shrink / grow host decision. ExpertCache::shrink(keep_bytes)
// keeps the segments whose start is below keep_bytes and unmaps the rest (vmm::unmap, C); grow(want_bytes)
// maps more segments while their end fits want_bytes (vmm::map, C). The HOST decision - how many segments
// to keep / grow, the bytes a shrink keeps, the slot counts after the resize - is pure integer arithmetic
// on the segment layout, computed in Blood (blood_m193.dll, m309_expert_cache_shrink_grow). The CUDA parts
// (cudaDeviceSynchronize, vmm::map/unmap, cuda_checkpoint, the residency_ table mutation) stay in C.
//
// Opt-in: BLOOD_M309_EXPERT_CACHE=1. Default (unset) is the stock ExpertCache::shrink / grow host decision.
// A Blood error (non-zero status) or a missing DLL fails closed to the stock path.
#pragma once

#include <cstdint>
#include <vector>

namespace basalt::core::m309 {

struct Result {
    bool ok = false;
    int64_t count = 0;             // shrink: keep count; grow: grow count (new_mapped - mapped_segs)
    int64_t kept_or_newmapped = 0; // shrink: kept_bytes (-1 when every mapped segment is kept); grow: new_mapped_segs
    int64_t slots_after = 0;       // shrink: slots_after_shrink; grow: live_slots after grow
    bool early_true = false;       // shrink: keep >= mapped_segs_ (nothing to unmap)
};

// mode 0 = shrink decision, mode 1 = grow decision. off/size are the segment layout starts/sizes
// (n_segs each); slot_ends is ExpertCache::off_ (the open_sized slot-end table, empty when not open_sized).
bool expert_cache_shrink_grow(int mode, const std::vector<int64_t>& off, const std::vector<int64_t>& size,
                              int64_t mapped_segs, int64_t kwant, int64_t n_segs, int64_t slots,
                              int64_t blob, int64_t full_bytes, const std::vector<uint64_t>& slot_ends,
                              Result& r);

// Success-only counter: incremented only when the Blood decision was consumed (ok).
std::uint64_t m309_calls();

// M309 fix (Sol audit): explicit runtime opt-in. True when the BLOOD_M309_EXPERT_CACHE env var is "1".
// The consumer (src/core/expert_cache.cpp) requires this in addition to the compile-time macro so OFF/ON
// can be compared in one process and a defined-but-zero macro does not silently enable the Blood path.
bool blood_enabled();

}  // namespace basalt::core::m309