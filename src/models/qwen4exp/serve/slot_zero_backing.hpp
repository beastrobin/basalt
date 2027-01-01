#pragma once
// Actual zero-slot owner protocol. A lazy fixed-state arena is reserved but not
// writable until its first cell is backed; map before any device clear.
#include "basalt/model/adapter.hpp"
#include <cstdint>
namespace basalt::models::qwen4exp::serve {
struct SlotZeroSide {
    int64_t fixed_cells = -1; // -1: ordinary/eager fixed state, not a lazy arena
    uint64_t mapped = 0;      // actual mapped bytes of all this side's KV ranges
};
// Exactly the established prompt-loan handoff when the required first
// backing sees a loan. The caller still owns settlement/release and flags.
template<class Finish, class ReadBack, class Ensure>
basalt::model::Result back_zero_state(bool lent,bool prompt_read,int64_t first,Finish&& finish,ReadBack&& read_back,Ensure&& ensure) {
    // Decode/vision/solo must not take another prompt owner's loan. Only
    // the prompt callers whose stock path already returns it may do so.
    if (!lent || !prompt_read) return ensure(first);
    if (const auto r=finish(); !r.ok()) return r;
    return read_back(first);
}
template<class Inspect, class Back, class Clear>
basalt::model::Result zero_backed_sides(int sides, int64_t keep_cells, Inspect&& inspect, Back&& back, Clear&& clear) {
    using basalt::model::Result;
    using basalt::model::Status;
    bool need_back = false;
    for (int k = 0; k < sides; ++k) {
        const SlotZeroSide s = inspect(k);
        if (s.fixed_cells < -1) return {Status::Error, "invalid lazy slot state backing"};
        // A pure clear of wholly unmapped ranges is CPU-only. If any other
        // ranges still hold data, map the fixed state before clearing it too.
        need_back = need_back || (s.fixed_cells == 0 && (keep_cells > 0 || s.mapped > 0));
    }
    if (need_back) {
        // One position maps the entire fixed state. The ordinary subsequent
        // admission/read still sizes the requested KV, not this reset.
        if (const Result r = back(1); !r.ok()) return r;
    }
    // Check every side after mapping before clearing ANY device state.
    for (int k = 0; k < sides; ++k) {
        const SlotZeroSide s = inspect(k);
        if (s.fixed_cells < -1 || (s.fixed_cells == 0 && (keep_cells > 0 || s.mapped > 0)))
            return {Status::Error, "lazy slot state remained unbacked before zero"};
    }
    for (int k = 0; k < sides; ++k) {
        const SlotZeroSide s = inspect(k);
        if (const Result r = clear(k, s.fixed_cells == 0); !r.ok()) return r;
    }
    return {};
}
}
