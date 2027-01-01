#pragma once
// M331 round_begin: read device-owned state in stock short-circuit order, and
// preserve the phase-local stock fallback when the opt-in Blood dispatch fails.
// This header has no device dependencies; the real Engine caller and CPU test
// share the same collector/dispatch boundary.
#include "basalt/core/astra_round_begin_host.hpp"
#include <utility>

namespace basalt::core::astra_round {

struct AdmissionSnapshot {
    bool pipe_on = false;
    int64_t stages = 0;
    bool vision = false, xq = false, job = false, pending = false, experts_home = false;
    int64_t max_t = 0;
    std::vector<VerifierHeld> held;
    AdmissionReason stock{};
};

template<class Verifier, class HasVision, class ExpertsHome, class MaxRows>
AdmissionSnapshot collect_admission(bool capture, bool pipe_on, int64_t stages, bool xq, bool job,
        bool pending, Verifier* const (&vs)[4], HasVision&& vision, ExpertsHome&& experts_home,
        MaxRows&& max_rows) {
    AdmissionSnapshot s;
    s.pipe_on = pipe_on; s.stages = stages; s.xq = xq; s.job = job; s.pending = pending;
    auto& a = s.stock;
    // Early reject needs no verifier object (even A1 is NULL on a single-stage model).
    // Unreached fields may remain false because mode 2 tests the same reason order.
    if (!pipe_on || stages != 2) a.why = 1;
    else if ((s.vision = vision())) a.why = 2;
    else if (xq || job || pending) a.why = 3;
    else if (!(s.experts_home = experts_home())) a.why = 7;
    else {
        s.max_t = max_rows();
        for (int k = 0; k < 4 && a.why == 0; ++k) {
            VerifierHeld h;
            // A missing verifier cannot be an admissible pipe. Encode it as not
            // zero-doorbell (reason 4), preserving the first-failing index.
            h.zero_doorbell = vs[k] && vs[k]->zero_doorbell();
            if (!h.zero_doorbell) a.why = 4;
            else if ((h.batch_streamed = vs[k]->batch_streamed())) a.why = 5;
            else for (int R = 1; R <= s.max_t && a.why == 0; ++R) {
                const bool held = vs[k]->batch_rows_held(R);
                if (capture) h.rows_held.push_back(held);
                if (!held) { a.why = 6; a.why_r = R; }
            }
            if (capture) s.held.push_back(std::move(h));
            if (a.why != 0) a.why_v = k;
        }
    }
    a.pipe_ok = a.why == 0;
    return s;
}

template<class Dispatch, class Status>
AdmissionReason choose_admission(bool enabled, const AdmissionSnapshot& s, Dispatch&& dispatch, Status&& status) {
    if (enabled) {
        auto a = dispatch(s.pipe_on, s.stages, s.vision, s.xq, s.job, s.pending,
                          s.experts_home, s.max_t, s.held);
        // Reject impossible output shape (protects the caller's 8-entry log
        // table). A captured rejection must retain its exact first-failure reason;
        // a typed dispatch error must always use the captured stock gate.
        if (status() == AstraP0Status::Ok && a.why >= 0 && a.why <= 7 &&
            a.pipe_ok == (a.why == 0) &&
            (s.stock.pipe_ok || (a.why == s.stock.why && a.why_v == s.stock.why_v && a.why_r == s.stock.why_r)) &&
            ((a.why >= 4 && a.why <= 6) ? (a.why_v >= 0 && a.why_v < 4) : a.why_v == -1) &&
            (a.why == 6 ? (a.why_r > 0 && a.why_r <= s.max_t) : a.why_r == 0)) return a;
    }
    return s.stock;
}

struct AdaptiveSnapshot {
    bool job;
    int64_t stage, was;
    bool pending_empty;
    int64_t win, every;
    bool multi_gpu, usage_nonempty;
    int branch;
};

template<class Dispatch, class Status>
AdaptiveReplan choose_adaptive(bool enabled, const AdaptiveSnapshot& s, Dispatch&& dispatch, Status&& status) {
    if (enabled) {
        const auto p = dispatch(s.job, s.stage, s.was, s.pending_empty, s.win, s.every,
                                s.multi_gpu, s.usage_nonempty, s.branch);
        if (status() == AstraP0Status::Ok) return p;
    }
    AdaptiveReplan p;
    p.do_ba_join = s.branch == 1 && s.job;
    p.do_xq_advance = s.branch == 1 && s.stage != 0;
    p.copy_trigger = s.branch == 1 && s.was == 1 && s.stage == 2;
    p.do_xq_round = s.branch == 1 && s.stage == 0 && s.every > 0 && s.win % s.every == 0;
    p.do_adapt = s.branch == 2 && s.every > 0 && s.win % s.every == 0 && s.pending_empty;
    return p;
}

template<class Counter>
int64_t advance_adaptive_window(Counter& win) { return ++win; }

}  // namespace basalt::core::astra_round
