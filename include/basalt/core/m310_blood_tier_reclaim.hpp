#pragma once
// M310 staged host policy. Device queries and mutation checkpoints remain
// in ExpertTier::reclaim. Weighted/mixed-rate fit_tiered_slots remains stock.
#include <cstdint>
#include <algorithm>

namespace basalt::core::m310 {
enum class Status { Ok, DllFail, BloodErr, Unsupported, Truncated, ThreadFail, Trap, Exc, BadPlan };
bool enabled();
Status last_status();
uint64_t m310_calls();

struct RoomPlan { uint64_t room, keep; };
struct RegrowPlan { bool all; int64_t room; };
bool room_plan(uint64_t modules, uint64_t reserve, int64_t main_homes, uint64_t floor,
               bool tiered, bool has_token, RoomPlan& out);
bool regrow_plan(uint64_t free_b, uint64_t floor, uint64_t keep, int64_t mapped,
                 int64_t full, RegrowPlan& out);
bool capacity_plan(uint64_t free_b, uint64_t room, uint64_t floor, uint64_t one_each,
                   int64_t want, int64_t& out);

// Shared selectors: pure planning is recomputed immediately at each caller boundary.
// A typed refusal/failure returns the original stock value, never a default sentinel.
inline RoomPlan room_or_stock(bool on, uint64_t modules, uint64_t reserve, int64_t main_homes,
                              uint64_t floor, bool tiered, bool has_token) {
    RoomPlan p{};
    if (on && room_plan(modules, reserve, main_homes, floor, tiered, has_token, p)) return p;
    const uint64_t m = tiered && has_token ? std::min<uint64_t>(modules, 128ull << 20) : modules;
    const uint64_t room = main_homes > 0 ? reserve : (m > 0 ? std::min(reserve, m) : reserve);
    return {room, tiered && has_token ? std::max(floor, room) : room + floor};
}

inline RegrowPlan regrow_or_stock(bool on, uint64_t free_b, uint64_t floor, uint64_t keep,
                                  int64_t mapped, int64_t full) {
    RegrowPlan p{};
    if (on && regrow_plan(free_b, floor, keep, mapped, full, p)) return p;
    const int64_t lent = full - mapped;
    const bool all = free_b >= floor + (uint64_t) lent;
    return {all, all ? lent : free_b > keep ? (int64_t) (free_b - keep) : 0};
}

// A mixed-rate/weighted arena must use the real stock planner: its costs
// depend on geometry that is intentionally not represented in this ABI.
template<class Stock>
int64_t capacity_or_stock(bool on, bool tiered_copies, uint64_t free_b, uint64_t room,
                          uint64_t floor, uint64_t one_each, int64_t want, Stock stock) {
    int64_t r = 0;
    if (on && !tiered_copies && capacity_plan(free_b, room, floor, one_each, want, r)) return r;
    return stock();
}
} // namespace basalt::core::m310
