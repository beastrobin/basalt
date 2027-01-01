#pragma once
// M306 safe containment. The unverified variable-length state replay ABI and
// its caller have been removed. Only the three actual deferred_restore.hpp
// Boolean predicates are migrated. All mutation, ranking, queue/copy rollback,
// oldest_slot, relocation and partial failure remain in original C++.
#include <cstdint>

namespace basalt::core::m306 {
enum class Predicate : uint64_t { CanDeferPeer = 0, ShouldDeferSlot = 1, PromptEndDrains = 2 };
enum class Status { Ok, DllFail, BloodErr, Unsupported, Truncated, ThreadFail, Trap, Exc, BadPlan };
bool enabled();
Status last_status();
uint64_t call_count();
bool try_predicate(Predicate pred, bool a, bool b, bool c, bool& result);
inline bool predicate_or_stock(Predicate pred, bool a, bool b, bool c, bool stock) {
    bool decision = false;
    if (enabled() && try_predicate(pred,a,b,c,decision)) return decision;
    return stock;
}
} // namespace basalt::core::m306
