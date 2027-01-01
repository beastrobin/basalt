#pragma once
// MF44 host decisions. These checked stock expressions are shared by the
// actual ring consumer and the ABI validator; output cannot alter the geometry
// or authorize a layer outside the stock domain.
#include <algorithm>
#include <cstdint>
#include <limits>

namespace basalt::core::mf44 {
bool blood_mf44_enabled();
enum class Mf44Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported, ThreadFail, Trap, Disabled, InvalidOutput };
Mf44Status last_status();
uint64_t call_count();

inline bool stock_target(uint64_t want, uint64_t lo, uint64_t hi, uint64_t stage, uint64_t& out) {
    if (stage == 0 || lo > hi) return false;
    if (want == 0) { out = 0; return true; }
    if (want >= hi) { out = hi; return true; }
    const uint64_t groups = want / stage + (want % stage != 0);
    const uint64_t rounded = groups >= UINT64_MAX / stage ? hi : (groups + 1) * stage;
    out = std::clamp(rounded, lo, hi);
    return true;
}
inline bool stock_fit(uint64_t free_b, uint64_t floor, uint64_t past, uint64_t stride, uint64_t& out) {
    if (stride == 0 || stride > UINT64_MAX / 2 || free_b < floor || free_b - floor < past) return false;
    out = (free_b - floor - past) / (2 * stride);
    return true;
}
inline bool stock_clamp(uint64_t want, uint64_t hi, uint64_t lo, uint64_t& out) {
    if (lo > hi) return false;
    out = std::clamp(want > 0 ? want : hi, lo, hi);
    return true;
}
inline uint64_t stock_slot(uint64_t moe_l) { return moe_l & 1; }
inline uint64_t stock_ram_first(uint64_t local, uint64_t cap) { return local > cap; }
inline uint64_t stock_start(int64_t moe_l, int64_t tier_n) { return moe_l >= 0 && moe_l < tier_n; }
inline uint64_t stock_ahead(uint64_t ring, uint64_t rows, uint64_t min_rows) { return ring == 1 && rows >= min_rows; }

uint64_t blood_ring_target_cap_ram_only(uint64_t want, uint64_t kRingMinExperts, uint64_t n_expert, uint64_t kStageExperts);
uint64_t blood_ring_open_fit(uint64_t free_b, uint64_t floor, uint64_t past, uint64_t stride_);
uint64_t blood_ring_open_cap_clamp(uint64_t want_cap, uint64_t n_expert, uint64_t kRingMinExperts);
uint64_t blood_ring_copy_slot(uint64_t moe_l);
uint64_t blood_ring_copy_ram_first(uint64_t local, uint64_t ring_cap_);
uint64_t blood_ring_start_valid(int64_t moe_l, int64_t tier_n);
uint64_t blood_ring_ahead_valid(uint64_t ring_, uint64_t T, uint64_t kRingRows);

// Actual consumer boundary: no dispatch when OFF; no unvalidated candidate
// can become an array index, capacity, or permission on any fallback path.
template<class Dispatch>
uint64_t consume(uint64_t stock, Dispatch&& dispatch) {
#if defined(BLOOD_MF44_ERNIE55_SESSION_RING_LIFECYCLE) && BLOOD_MF44_ERNIE55_SESSION_RING_LIFECYCLE
    if (blood_mf44_enabled()) {
        const uint64_t v = dispatch();
        if (last_status() == Mf44Status::Ok && v == stock) return v;
    }
#else
    (void) dispatch;
#endif
    return stock;
}
}  // namespace basalt::core::mf44
