// src/models/qwen4exp/serve/batch.cpp - the batch slots' rounds on Flash-Next: the shared rounds (batch_round.cpp) over
// the slots' sessions (slot_session.cpp), with the elastic KV and the adaptive tier between rounds.
#include "basalt/core/device_copy.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/decode_host_timing.hpp"
#include "basalt/core/window_clock.hpp"
#include "basalt/core/astra_slot_window_host.hpp"   // Astra P1 (M320): the batch window assembly + result adjudication Blood bridge
#include "basalt/core/astra_round_phase.hpp"   // Astra P0 (M325): phased capture and typed fallback
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "session.hpp"

#include <algorithm>

namespace basalt::models::qwen4exp::serve {

uint64_t Engine::row_hash(int c, int t) {
    lh_buf.resize((size_t) n_vocab);
    if (!chain(c).v0->copy_logits(t, lh_buf.data())) return 0;
    uint64_t h = 1469598103934665603ull;
    const uint32_t* w = reinterpret_cast<const uint32_t*>(lh_buf.data());
    for (size_t i = 0; i < lh_buf.size(); ++i) { h ^= w[i]; h *= 1099511628211ull; }
    return h;
}

// Before each round of the shared engine: the adaptive tier follows what all the slots' rows route (a round every
// --adapt-every windows).  Its steps are taken once their copies are done; the copies out of the RAM tier (which may read the
// experts file) are queued from a worker thread beside the windows, so no window waits for one.
bool Engine::round_begin(int running, std::string& e) {
    // Astra P0 (M325): under BLOOD_ASTRA_ROUND_BEGIN Blood decides the round's host planning. C++ keeps the
    // actual device / OS operations and RE-CAPTURES the state between apply_pending / ba_join / xq_advance (the
    // mode 1 re-plan), so the round is planned in phases, never from one round-start snapshot.
#ifdef BLOOD_ASTRA_ROUND_BEGIN
    const bool rb_blood = basalt::core::astra_round::blood_m325_enabled();
    const bool rb_loan_pending = (loan_return_.residency_pending || (o.batch > 1 && (loan_return_.state.active() || !loan_return_.failed.empty())));
    // M331 (Luna's second defect): OFF must NEVER dispatch into Blood. The old code called blood_round_plan
    // UNCONDITIONALLY (even with rb_blood=false) and astra_round_begin_host.cpp's rb_run counted the dispatch
    // as success regardless of env, so BLOOD_ASTRA_ROUND_BEGIN=OFF was invalid (it still dispatched into Blood
    // + counted, m325_round_calls > 0 with the flag off). Now OFF -> blood_round_plan is NOT called (no Blood
    // dispatch at all), rb_ok=false, and the EXACT stock values are used downstream (typed fallback). ON ->
    // dispatch, rb_ok = the Blood status.
    basalt::core::astra_round::RoundPlan rb_plan{};
    bool rb_ok = false;
    if (rb_blood) {
        rb_plan = basalt::core::astra_round::blood_round_plan(
            rb_loan_pending, pipe_since_upkeep_ > 0, pipe_since_upkeep_ >= Engine::kPipeUpkeepJobs, keep_own_,
            batch_adapt, false, xq_stage != 0, ba_job, pending.empty(), multi_gpu, !drive.d.usage.empty(),
            o.adapt_every, ba_win, bt_windows, running, give_back_due_);
        rb_ok = basalt::core::astra_round::last_status() == basalt::core::astra_round::AstraP0Status::Ok;
    }
#endif
    // A multi-slot server completes the return here, before the adaptive round ranks: ranking around the
    // loan-protected experts would pick different victims than the synchronous refill's restored residency.
#ifdef BLOOD_ASTRA_ROUND_BEGIN
    if ((rb_ok ? rb_plan.do_finish_loan_return : rb_loan_pending) && !finish_loan_return(true, e)) return false;
    if (rb_ok ? rb_plan.bt_drain_inc : (pipe_since_upkeep_ > 0)) {   // round_begin runs only on the serial path, so a count here is exactly one drain
        ++bt_drain;
        if (rb_ok ? rb_plan.bt_drain_upkeep_inc : (pipe_since_upkeep_ >= Engine::kPipeUpkeepJobs)) ++bt_drain_upkeep;
    }
#else
    if ((loan_return_.residency_pending || (o.batch > 1 && (loan_return_.state.active() || !loan_return_.failed.empty()))) &&
        !finish_loan_return(true, e)) return false;
    if (pipe_since_upkeep_ > 0) {   // round_begin runs only on the serial path, so a count here is exactly one drain
        ++bt_drain;
        if (pipe_since_upkeep_ >= Engine::kPipeUpkeepJobs) ++bt_drain_upkeep;
    }
#endif
    pipe_since_upkeep_ = 0;   // (nothing is in flight here: the pipeline's upkeep is this call)
    pipe_ok_ = false;
#ifdef BLOOD_ASTRA_ROUND_BEGIN
    if (rb_ok ? rb_plan.do_release_kept : !keep_own_) {   // the buffers a read kept for the admission that followed it: reclaimed only while no read is open
#else
    if (!keep_own_) {   // the buffers a read kept for the admission that followed it: reclaimed only while no read is open
#endif
        release_kept_own();
    }
    const Clock::time_point rb0 = Clock::now();
    if (last_window_end_ != Clock::time_point{}) bt_gap += std::chrono::duration<double, std::milli>(rb0 - last_window_end_).count();
    if (bt_windows >= 256) {   // the engine's share of a round and the window's, over the last 256 windows
        const double w = (double) bt_windows;
        const double st0_ms = ver.ms_stage_run + (pipe_batch_on ? ver_b.ms_stage_run : 0.0);
        const double st1_ms = n_stages > 1 ? stage_ver(1).ms_stage_run + (pipe_batch_on ? stage_verb(1).ms_stage_run : 0.0) : 0.0;
        const double pj = (double) std::max<int64_t>(1, bt_pipe);
        basalt::log::info("basalt batch", "%lld windows, %.2f rows each: window %.2f ms (commit %.2f, draft %.2f), between windows %.2f ms, "
                          "round upkeep %.2f ms, stage0 %.2f ms, stage1 %.2f ms, pipelined %lld (chain A %lld, chain B %lld), s0 %.2f ms, s1 %.2f ms, drains %lld (%lld for upkeep)",
                          (long long) bt_windows, bt_rows / w, bt_run / w, bt_commit / w, bt_draft / w, bt_gap / w, bt_up / w, st0_ms / w, st1_ms / w,
                          (long long) bt_pipe, (long long) bt_chain[0], (long long) bt_chain[1], bt_s0 / pj, bt_s1 / pj,
                          (long long) bt_drain, (long long) bt_drain_upkeep);
        for (int st = 0; st < n_stages; ++st) stage_ver(st).ms_stage_run = 0;
        if (pipe_batch_on)
            for (int st = 0; st < 2; ++st) stage_verb(st).ms_stage_run = 0;
        bt_pipe = bt_chain[0] = bt_chain[1] = 0;
        bt_drain = bt_drain_upkeep = 0;
        bt_s0 = bt_s1 = 0;
        {   // the windows' host side by section, and the experts the CPU served, a window and a layer
            const auto& d = drive.d;
            const DispSnap n1{ver.ms_wait, ver.ms_pool, ver.ms_host, d.ms_plan, d.ms_actq, d.ms_jobs, d.ms_run, d.multi_misses, d.multi_entries, d.cache_hits, d.pcie_experts, d.peer_entries};
            const double L = (double) g.n_layers;
            basalt::log::info("basalt batch", "per window: GPU-reach wait %.2f ms, host per layer %.2f ms (plan %.2f, activations %.2f, jobs %.2f, CPU run %.2f), stage %.2f; "
                              "per layer: %.2f CPU experts (%.2f entries), %.2f VRAM hits, %.2f over PCIe, %.2f on the peer GPU; staged copies %.1f GB/s measured",
                              (n1.wait - bt_ds.wait) / w, (n1.pool - bt_ds.pool) / w, (n1.plan - bt_ds.plan) / w, (n1.actq - bt_ds.actq) / w,
                              (n1.jobs - bt_ds.jobs) / w, (n1.run - bt_ds.run) / w, (n1.host - bt_ds.host) / w,
                              (double) (n1.misses - bt_ds.misses) / (w * L), (double) (n1.entries - bt_ds.entries) / (w * L),
                              (double) (n1.hits - bt_ds.hits) / (w * L), (double) (n1.pcie - bt_ds.pcie) / (w * L), (double) (n1.peer - bt_ds.peer) / (w * L), link_gbps_);
            bt_ds = n1;
        }
        const std::string pr = ver.profile_report();   // --profile: the window's GPU stages
        if (!pr.empty()) basalt::log::raw("basalt batch GPU stages (ms/window):%s\n", pr.c_str());
        basalt::log::info("basalt batch", "per window: %.2f slots, %.2f tokens kept, %.2f drafts offered, %.2f accepted",
                          (double) bt_slotwin / w, (double) bt_tokens / w, (double) bt_dr_off / w, (double) bt_dr_acc / w);
        bt_slotwin = bt_tokens = bt_dr_off = bt_dr_acc = 0;
        bt_windows = bt_rows = 0;
        bt_run = bt_commit = bt_draft = bt_gap = bt_up = 0;
    }
#ifdef BLOOD_ASTRA_ROUND_BEGIN
    slots_running_ = rb_ok ? (int) rb_plan.slots_running : running;
    kv_keep_routed = rb_ok ? rb_plan.kv_keep_routed : (running > 1);   // a fit while slots decode keeps their routed experts
#else
    slots_running_ = running;
    kv_keep_routed = running > 1;   // a fit while slots decode keeps their routed experts
#endif
    chains_[1].unkept = false;   // nothing is in flight here: a stage 0 that failed after its reserve must not hold the flag
#ifdef BLOOD_ASTRA_ROUND_BEGIN
    if (rb_ok ? rb_plan.do_give_back : give_back_due_) {
#else
    if (give_back_due_) {
#endif
        give_back_due_ = false;
        std::string ge;
        if (!pipe_give_back(ge) && !ge.empty()) basalt::log::warn("basalt serve", "pipe batch: chain B keeps its VRAM (%s)", ge.c_str());
    }
    trims_due_apply();
    room_take();
    using Host = basalt::core::DecodeHostTiming;
    Host::mark(-1);
    apply_pending(o.reproducible);   // --reproducible: swaps take their next phase at each round
    Host::mark(Host::kApplyPending);
    bool any_loan_out = false;
    for (const PfPart& p : pf_parts) any_loan_out = any_loan_out || !p.lent.empty();
#ifdef BLOOD_ASTRA_ROUND_BEGIN
    // RE-CAPTURE after apply_pending: any_loan_out is now the real value (apply_pending may have changed
    // pf_parts.lent), so the adaptive branch is re-planned on the recaptured state, not the round-start snapshot.
    if (rb_blood) {
        rb_plan = basalt::core::astra_round::blood_round_plan(
            rb_loan_pending, false, false, keep_own_, batch_adapt, any_loan_out, xq_stage != 0, ba_job,
            // In mode 0 ba_win is used only for the post-increment stats flag.
            pending.empty(), multi_gpu, !drive.d.usage.empty(), o.adapt_every, ba_win + 1, bt_windows, running, give_back_due_);
        rb_ok = basalt::core::astra_round::last_status() == basalt::core::astra_round::AstraP0Status::Ok;
    }
    const int rb_branch = rb_ok ? rb_plan.adaptive_branch : (batch_adapt && !any_loan_out ? 1 : (multi_gpu && !drive.d.usage.empty() && o.adapt_every > 0 ? 2 : 0));
#else
    const int rb_branch = (batch_adapt && !any_loan_out) ? 1 : ((multi_gpu && !drive.d.usage.empty() && o.adapt_every > 0) ? 2 : 0);
#endif
#ifdef BLOOD_ASTRA_ROUND_BEGIN
    // Re-read mutable fields at each phase. Each result has its own typed status;
    // an earlier failure must not bypass later recapture, nor a prior Ok mask it.
    auto rb_phase = [&](int was, int branch) {
        using namespace basalt::core::astra_round;
        return choose_adaptive(rb_blood, {ba_job, xq_stage, was, pending.empty(), ba_win,
                                         o.adapt_every, multi_gpu, !drive.d.usage.empty(), branch},
                               blood_adaptive_replan, last_status);
    };
#endif
    if (rb_branch == 1) {
        const Clock::time_point ta = Clock::now();
        bool ok = true, acted = false;
        ++ba_win;
        // each step lands at its window count, whether or not the copies are done (the window waits for them): which
        // experts the GPU computes and which the CPU does round differently, so a swap landing when a copy happens to
        // finish would change a row's bits from run to run
#ifdef BLOOD_ASTRA_ROUND_BEGIN
        if (rb_phase(xq_stage, 1).do_ba_join) {
#else
        if (ba_job) {
#endif
            Host::mark(-1);
            ba_join();
            Host::mark(Host::kAdaptJoin);
        }
        {
#ifdef BLOOD_ASTRA_ROUND_BEGIN
            // Replan after the join, then again after a successful xq_advance;
            // copy_trigger needs the *observed* pre/post stage transition.
            const auto rb_replan = rb_phase(xq_stage, 1);
            if (rb_replan.do_xq_advance) {
#else
            if (xq_stage != 0) {
#endif
                const int was = xq_stage;
                ok = xq_advance(true);
                // the copies are taken here, on the windows' thread, so the next window's launch cannot reach
                // for them while the worker runs them
#ifdef BLOOD_ASTRA_ROUND_BEGIN
                if (ok && rb_phase(was, 1).copy_trigger) {
#else
                if (ok && was == 1 && xq_stage == 2) {
#endif
                    if (std::function<void()> copies = ver.take_post_launch()) {
                        if (basalt::core::diagnostics().decode_timing) {
                            ba_thr.run([this, copies = std::move(copies)] {
                                const auto start = Clock::now();
                                copies();
                                adapt_worker_ns.fetch_add((uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                              Clock::now() - start).count(), std::memory_order_relaxed);
                            });
                        } else {
                            ba_thr.run(std::move(copies));
                        }
                        ba_job = true;
                    }
                }
                acted = true;
            }
#ifdef BLOOD_ASTRA_ROUND_BEGIN
            else if (rb_replan.do_xq_round) {
#else
            else if (ba_win % o.adapt_every == 0) {
#endif
                const int64_t np0 = xq_noplace;
                ok = xq_round();
                ba_swaps += (int64_t) xq.size();
                ba_noplace += xq_noplace - np0;
                ++ba_rounds;
                acted = true;
            }
        }
        std::string perr;
        if (ok && acted && !ver.dm_presync(perr)) basalt::log::warn("basalt serve", "%s", perr.c_str());
        if (!ok) { e = "an adaptive refill failed"; return false; }
        ba_ms += std::chrono::duration<double, std::milli>(Clock::now() - ta).count();
#ifdef BLOOD_ASTRA_ROUND_BEGIN
        if (rb_ok ? rb_plan.stats_2000 : (ba_win % 2000 == 0 && ba_win > 0)) {   // the swap rate and the hit rate over the last 2000 windows
#else
        if (ba_win % 2000 == 0 && ba_win > 0) {   // the swap rate and the hit rate over the last 2000 windows
#endif
            const int64_t h = drive.d.cache_hits, m = drive.d.multi_misses;
            basalt::log::info("basalt batch adapt", "window %lld: %lld swaps in %lld rounds, VRAM hits %.2f and CPU "
                                 "experts %.2f per layer-window, %lld rounds ranked during the drafts", (long long) ba_win,
                         (long long) (ba_swaps - ba_swaps_l), (long long) (ba_rounds - ba_rounds_l),
                         (double) (h - ba_h_l) / (2000.0 * g.n_layers), (double) (m - ba_m_l) / (2000.0 * g.n_layers),
                         (long long) (ba_ahead - ba_ahead_l));
            ba_swaps_l = ba_swaps; ba_rounds_l = ba_rounds; ba_h_l = h; ba_m_l = m; ba_ahead_l = ba_ahead;
        }
    } else if (rb_branch == 2) {
        // a layer split: the plain round; each swap stays inside its layer's own stage cache
        const Clock::time_point ta = Clock::now();
#ifdef BLOOD_ASTRA_ROUND_BEGIN
        // Exactly one increment on ON, OFF, or typed failure. Pass that actual
        // post-increment value to the adaptive planner.
        basalt::core::astra_round::advance_adaptive_window(ba_win);
        if (rb_phase(xq_stage, 2).do_adapt) {
#else
        if (++ba_win % o.adapt_every == 0 && pending.empty()) {
#endif
            if (!adapt()) { e = "an adaptive refill failed"; return false; }
            if (!pending.empty()) {
                res_upload();   // the evicted experts leave every device's table before the next window
                ba_swaps += (int64_t) pending.size();
            }
            ++ba_rounds;
        }
        ba_ms += std::chrono::duration<double, std::milli>(Clock::now() - ta).count();
#ifdef BLOOD_ASTRA_ROUND_BEGIN
        if (rb_ok ? rb_plan.stats_2000 : (ba_win % 2000 == 0 && ba_win > 0)) {   // the swap rate and the hit rate over the last 2000 windows
#else
        if (ba_win % 2000 == 0 && ba_win > 0) {   // the swap rate and the hit rate over the last 2000 windows
#endif
            const int64_t h = drive.d.cache_hits, m = drive.d.multi_misses;
            basalt::log::info("basalt batch adapt", "split window %lld: %lld swaps in %lld rounds, VRAM hits %.2f and CPU "
                                 "experts %.2f per layer-window", (long long) ba_win, (long long) (ba_swaps - ba_swaps_l),
                         (long long) (ba_rounds - ba_rounds_l), (double) (h - ba_h_l) / (2000.0 * g.n_layers),
                         (double) (m - ba_m_l) / (2000.0 * g.n_layers));
            ba_swaps_l = ba_swaps; ba_rounds_l = ba_rounds; ba_h_l = h; ba_m_l = m;
        }
    }
    {   // the pipeline's standing conditions: nothing changes them until the next round_begin (a KV move clears pipe_ok_;
        // swaps start here, loans and reads are commands, which drain the pipeline first, and a window whose graphs are
        // held captures nothing)
        // Capture only the state that stock would read. Early reasons 1/2/3/7
        // must never touch any verifier (the second chain can legally be absent).
        using namespace basalt::core::astra_round;
        basalt::core::Verifier* const vs[4] = {chains_[0].v0, chains_[0].v1, chains_[1].v0, chains_[1].v1};
#ifdef BLOOD_ASTRA_ROUND_BEGIN
        const bool capture = rb_blood;
#else
        const bool capture = false;
#endif
        const auto state = collect_admission(capture, pipe_batch_on, n_stages, xq_stage != 0,
            ba_job, !pending.empty(), vs,
            [&] { return std::any_of(vis_slot.begin(), vis_slot.end(), [](const SlotVision& s) { return !s.imgs.empty(); }); },
            [&] { return pipe_experts_home(); }, [&] { return ver.max_t(); });
#ifdef BLOOD_ASTRA_ROUND_BEGIN
        // Early rejects still dispatch mode 2 with an empty verifier vector.
        // No query is repeated on typed fallback; use the exact captured stock gate.
        const auto admission = choose_admission(rb_blood, state, blood_admission_reason, last_status);
#else
        const auto admission = state.stock;
#endif
        const int why = admission.why, why_v = admission.why_v, why_r = admission.why_r;
        pipe_ok_ = why == 0;
        if (pipe_batch_on && !o.diag_batch_check && why != pipe_why_) {   // once per change
            static const char* const text[8] = {"on", "off: no second chain", "off: pictures are loaded (the image positions reach one chain)",
                                                "off: an expert swap is in flight", "off: a verifier's windows ring the host (not zero-doorbell)",
                                                "off: a slot's K/V is streamed", "off: a row count's graphs are not captured",
                                                "off: experts are out of VRAM"};
            basalt::log::info("basalt batch", "pipe batch: %s (verifier %d of A0 A1 B0 B1, rows %d)", text[why], why_v, why_r);
            pipe_why_ = why;
        }
    }
    bt_up += std::chrono::duration<double, std::milli>(Clock::now() - rb0).count();
    Host::mark(-1);
    return true;
}

// One window of the slots' segments on the verifier: segment i is reqs[i] in slot ss[i]'s state.  The last window's
// commit lands first; each row's pick goes to win_out.  The window is two halves: s0 runs settle, the rings, the slot
// tables and the card-0 stage; s1 runs the stages after it (the chain's tail) and the counters.
bool Engine::slot_windows(Session* const* ss, const basalt::model::DecodeRequest* reqs, int n, std::string& e) {
    WinArgs w;
    return slot_windows_s0(ss, reqs, n, 0, w, e) && slot_windows_s1(w, e);
}

uint64_t Session::adapter_id(const std::string& name, bool& known) const {
    return basalt::adapter::id_of(e_.g.adapters, name, known);
}

bool Session::adapter_decode_only(uint64_t id) const {
    return basalt::adapter::decode_only_of(e_.g.adapters, id);
}

void Session::set_adapter(uint64_t id) {
    if (e_.g.adapters != nullptr) e_.slot_adapter[(size_t) b_] = e_.g.adapters->by_id(id);
}

bool Engine::slot_windows_s0(Session* const* ss, const basalt::model::DecodeRequest* reqs, int n, int c, WinArgs& w, std::string& e) {
    constexpr int MR = basalt::kernels::kVerifyMaxT;
    struct SlotDrawn { bool valid; int64_t pos; int32_t anchor; int n; int bank; } drawn[MR];
    for (int i = 0; i < n; ++i) {
        Session& s = *ss[i];
        if (i < MR) drawn[i] = {s.drawn_valid_, s.drawn_pos_, s.drawn_anchor_, s.drawn_n_, s.drawn_bank_};
        s.clear_drawn();
    }
    if (n < 1 || n > MR) { e = "a batch window of " + std::to_string(n) + " segments"; return false; }
    tp_recover(false);
    solo_leave(e);
    // both chains settle: the other chain's open commit must land before this window reads the slot state
    if (!commit_settle(e)) return false;
    w.chain = c & 1;
    Chain& ch = chain(c);
    int* const slots = w.slots;
    int* const lens = w.lens;
    int64_t* const pos = w.pos;
    int32_t* const tok = w.tok;
    int R = 0, pen_h = 0;
    for (int i = 0; i < n; ++i)
        if (!df_rings(ss[i]->b_, e)) return false;
#ifdef BLOOD_ASTRA_SLOT_WINDOW
    if (basalt::core::astra::blood_m320_enabled()) {
        // Astra P1 (M320): the window assembly in pure Blood (astra_slot_window_host mode 0): the slots / lens / pos /
        // tok assembly + the per-slot r0 / rows / pos0 / own / reading_win, the draft reuse decision (the sampling
        // conditions, the bank, the position, the anchor, the length, the per-token match), the penalty-history matrix
        // (left-padded -1 at the widest history width), the per-row adapter expansion (non-piped). C++ keeps the actual
        // data / device copies (the penalty-history device_copy) + the executor (run_slot_segs_one) + the side effects
        // (clear_drawn above, df_rings, set_slot_sampling, set_batch_history, the dflash2 device pointers). Coordinate
        // with TK (the expert cache slot layout / the dflash2 device pointers stay C++); M292 untouched (OFF both arms).
        std::vector<basalt::core::astra::ReqInput> ri(n);
        std::vector<basalt::core::astra::SlotInput> si(n);
        for (int i = 0; i < n; ++i) {
            const basalt::model::DecodeRequest& r = reqs[i];
            Session& s = *ss[i];
            basalt::kernels::SamplerParams sp = s.sampling(r);
            ri[i].n_tokens = r.n_tokens; ri[i].pos = r.pos; ri[i].drawn_drafts = r.drawn_drafts;
            ri[i].history_len = r.history != nullptr ? r.history_len : 0;
            ri[i].has_history = r.history != nullptr;
            ri[i].sp_draw_drafts = sp.draw_drafts; ri[i].sp_greedy = sp.greedy;
            ri[i].sp_temperature_positive = sp.temperature > 0.0f;
            ri[i].tokens.assign(r.tokens, r.tokens + r.n_tokens);
            if (r.history != nullptr) ri[i].history.assign(r.history, r.history + (size_t) r.n_tokens * r.history_len);
            si[i].b = s.b_; si[i].drawn_valid = drawn[i].valid; si[i].drawn_pos = drawn[i].pos;
            si[i].drawn_anchor = drawn[i].anchor; si[i].drawn_n = drawn[i].n; si[i].drawn_bank = drawn[i].bank;
            si[i].n_dr = s.n_dr_; si[i].dr.assign(s.dr_, s.dr_ + s.n_dr_);
            si[i].adapter_of = adapter_of(s.b_);
        }
        const float draw_scale = (float) basalt::core::exp_flag("df2_draw_temp", 0.4);
        auto wa = basalt::core::astra::blood_window_assemble(n, MR, df_on, pipe_batch_on, draw_scale > 0.0f,
                w.piped, g.adapters != nullptr && g.adapters->experts(), c & 1,
                df_on ? (int64_t) dflash2.config().top_k : 0, ri, si);
        if (wa.code == 1) { e = "a batch window of " + std::to_string(n) + " segments"; return false; }
        if (wa.code == 2) { e = "a batch window of more than " + std::to_string(MR) + " rows"; return false; }
        if (wa.code == 0) {
            int Rb = 0;
            for (int i = 0; i < n; ++i) {
                const basalt::model::DecodeRequest& r = reqs[i];
                Session& s = *ss[i];
                s.chain_ = c & 1;
                slots[i] = wa.slots[i];
                basalt::kernels::SamplerParams sp = s.sampling(r);
                s.last_sp_ = sp;
                sp.n_drawn = wa.n_drawn[i];
                sp.drafts = nullptr; sp.q_ids = nullptr; sp.q_p = nullptr; sp.q_n = 0;
                if (wa.n_drawn[i] > 0) {
                    sp.q_ids = dflash2.slot_q_ids_dev(s.b_, drawn[i].bank);
                    sp.q_p = dflash2.slot_q_p_dev(s.b_, drawn[i].bank);
                    sp.q_n = (int) wa.draft_top_k;
                }
                ch.v0->set_slot_sampling(s.b_, sp);
                if (g.adapters != nullptr) ch.v0->set_slot_adapter(s.b_, adapter_of(s.b_));
                lens[i] = wa.lens[i];
                pos[i] = wa.pos[i];
                s.r0_ = Rb;
                s.rows_ = r.n_tokens;
                s.pos0_ = r.pos;
                s.own_ = r.drawn_drafts;
                s.reading_win_ = r.sampling == nullptr;
                if (df_on && s.reading_win_) dflash2.note_prompt(r.tokens, r.n_tokens);
                std::copy(wa.tok.data() + Rb, wa.tok.data() + Rb + r.n_tokens, tok + Rb);
                Rb += r.n_tokens;
            }
            int pen_hb = (int) wa.pen_h;
            int32_t* dhb = (c & 1) != 0 && d_hist_b != nullptr ? d_hist_b : d_hist;
            if (pen_hb > 0) {
                const basalt::core::OnDevice on_h(hist_dev);
                if (basalt::core::device_copy(dhb, wa.penalty.data(), (size_t) Rb * (size_t) pen_hb * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
                    e = "batch: the penalty histories could not be staged"; return false;
                }
            }
            ch.v0->set_batch_history(pen_hb > 0 ? dhb : nullptr, pen_hb);
            if (!w.piped) {
                drive.d.layers = 0; drive.d.experts = 0; drive.d.failed = false; drive.d.row_adapter = nullptr;
                if (wa.row_adapter_active) {
                    row_adapter.assign(wa.row_adapter.begin(), wa.row_adapter.end());
                    drive.d.adapters = g.adapters; drive.d.row_adapter = row_adapter.data();
                }
            }
            if (!finish_loan_return(o.batch > 1 || !ver.loan_cpu_misses(Rb), e)) return false;
            w.n = n; w.R = Rb; w.w0 = Clock::now();
            if (!ch.v0->run_slot_segs_one(slots, lens, n, tok, pos, win_pool_fn, w.chain != 0 ? (void*) &split_drive_b : win_pool_user, ch.out, e)) {
                auto adj = basalt::core::astra::blood_adjudicate(false, false, w.piped, ch.v0->zero_doorbell(),
                        ch.v1 ? ch.v1->zero_doorbell() : false, drive.d.failed, drive.d.fail != nullptr, false);
                if (adj.fail_code == 1 && drive.d.fail) e = drive.d.fail;
                if (adj.fold_revoke) ch.v0->fold_revoke_window();
                return false;
            }
            return true;
        }
        // wa.code < 0 (DllFail / BloodErr / Truncated / Exc / Unsupported) -> fall through to stock (typed fallback).
    }
#endif
    for (int i = 0; i < n; ++i) {
        const basalt::model::DecodeRequest& r = reqs[i];
        if (r.n_tokens < 1 || R + r.n_tokens > MR) { e = "a batch window of more than " + std::to_string(MR) + " rows"; return false; }
        Session& s = *ss[i];
        s.chain_ = c & 1;
        slots[i] = s.b_;
        {   // the slot's draws: the request's sampling and its draw counter (greedy without one)
            basalt::kernels::SamplerParams sp = s.sampling(r);
            s.last_sp_ = sp;
            sp.n_drawn = 0;
            sp.drafts = nullptr;
            sp.q_ids = nullptr;
            sp.q_p = nullptr;
            sp.q_n = 0;
            const float draw_scale = (float) basalt::core::exp_flag("df2_draw_temp", 0.4);
            if (df_on && draw_scale > 0.0f && sp.draw_drafts && !sp.greedy && sp.temperature > 0.0f && r.drawn_drafts &&
                r.n_tokens > 1 && drawn[i].valid && (!pipe_batch_on || drawn[i].bank == (c & 1)) &&
                drawn[i].pos == r.pos && drawn[i].anchor == r.tokens[0] &&
                r.n_tokens - 1 <= drawn[i].n && r.n_tokens - 1 <= s.n_dr_) {
                bool match = true;
                for (int j = 0; j < r.n_tokens - 1; ++j)
                    if (r.tokens[j + 1] != s.dr_[j]) { match = false; break; }
                if (match) {
                    sp.n_drawn = r.n_tokens - 1;
                    sp.q_ids = dflash2.slot_q_ids_dev(s.b_, drawn[i].bank);
                    sp.q_p = dflash2.slot_q_p_dev(s.b_, drawn[i].bank);
                    sp.q_n = dflash2.config().top_k;
                }
            }
            ch.v0->set_slot_sampling(s.b_, sp);
            if (g.adapters != nullptr) ch.v0->set_slot_adapter(s.b_, adapter_of(s.b_));
        }
        lens[i] = r.n_tokens;
        pos[i] = r.pos;
        s.r0_ = R;
        s.rows_ = r.n_tokens;
        s.pos0_ = r.pos;
        s.own_ = r.drawn_drafts;
        s.reading_win_ = r.sampling == nullptr;
        if (df_on && s.reading_win_) dflash2.note_prompt(r.tokens, r.n_tokens);   // folded prompt read: rare words for the draft list
        std::copy(r.tokens, r.tokens + r.n_tokens, tok + R);
        R += r.n_tokens;
        if (r.history != nullptr) pen_h = std::max(pen_h, r.history_len);
    }
    // the penalty histories, one row of pen_h per window row: a segment's rows as its window gave them, -1 in front (the
    // sampler reads only a row's last penalty_last_n); a window without penalties hands the sampler no buffer
    int32_t* const dh = (c & 1) != 0 && d_hist_b != nullptr ? d_hist_b : d_hist;   // each chain its own buffer
    if (pen_h > 0) {
        for (int i = 0; i < n; ++i) {
            const basalt::model::DecodeRequest& r = reqs[i];
            const int hl = r.history != nullptr ? r.history_len : 0;
            for (int j = 0; j < r.n_tokens; ++j) {
                int32_t* row = hist_stage.data() + (size_t) (ss[i]->r0_ + j) * (size_t) pen_h;
                std::fill(row, row + (pen_h - hl), -1);
                if (hl > 0) std::copy(r.history + (size_t) j * hl, r.history + (size_t) (j + 1) * hl, row + (pen_h - hl));
            }
        }
        const basalt::core::OnDevice on_h(hist_dev);
        if (basalt::core::device_copy(dh, hist_stage.data(), (size_t) R * (size_t) pen_h * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            e = "batch: the penalty histories could not be staged";
            return false;
        }
    }
    ch.v0->set_batch_history(pen_h > 0 ? dh : nullptr, pen_h);
    if (!w.piped) {   // (a staged window rings no layer: it never reaches the host dispatch, and another thread may)
        drive.d.layers = 0;
        drive.d.experts = 0;
        drive.d.failed = false;
        drive.d.row_adapter = nullptr;
        if (adapter_of(slots[0]) >= 0 && g.adapters->experts()) {
            row_adapter.clear();
            for (int i = 0; i < n; ++i) row_adapter.insert(row_adapter.end(), (size_t) lens[i], adapter_of(slots[i]));
            drive.d.adapters = g.adapters;
            drive.d.row_adapter = row_adapter.data();
        }
    }
    // A multi-slot server waits for the whole publication, never routing around a missing expert.
    if (!finish_loan_return(o.batch > 1 || !ver.loan_cpu_misses(R), e)) return false;
    w.n = n;
    w.R = R;
    w.w0 = Clock::now();
    if (!ch.v0->run_slot_segs_one(slots, lens, n, tok, pos, win_pool_fn, w.chain != 0 ? (void*) &split_drive_b : win_pool_user, ch.out, e)) {
        if ((!w.piped || !ch.v0->zero_doorbell()) && drive.d.failed && drive.d.fail) e = drive.d.fail;
        if (!w.piped && drive.d.failed) ch.v0->fold_revoke_window();   // the verifier confirmed a window whose pool failed
        return false;
    }
    return true;
}

// The chain's tail: each stage after the card-0 one runs its window, one after the other, into the same picks.
bool Engine::slot_windows_s1(WinArgs& w, std::string& e) {
    bool ok = true;
    Chain& ch = chain(w.chain);
    for (basalt::core::Verifier* v = ch.v0; ok && v->continues();) {
        basalt::core::Verifier* nx = v->next_stage();
        ok = nx->run_slot_segs_one(w.slots, w.lens, w.n, w.tok, w.pos, win_pool_fn, v->next_user(), ch.out, e);
        v = nx;
    }
#ifdef BLOOD_ASTRA_SLOT_WINDOW
    if (basalt::core::astra::blood_m320_enabled()) {
        // Astra P1 (M320): the S0 / S1 different revoke / failed order adjudication in pure Blood (mode 1). s0 already
        // ran (card-0 stage ok), so s0_ok = true here; ok is the chain tail's result. C++ keeps the executor
        // (run_slot_segs_one above), fold_revoke_window, the counters. Blood decides the failure / revoke / success
        // order; a missing DLL / a Blood error / a typed unsupported falls through to stock (typed fallback).
        auto adj = basalt::core::astra::blood_adjudicate(true, ok, w.piped, ch.v0->zero_doorbell(), ch.v1->zero_doorbell(),
                drive.d.failed, drive.d.fail != nullptr, loan_return_.state.active());
        if (!adj.final_ok) {
            if (adj.fail_code == 1 && drive.d.fail) e = drive.d.fail;
            if (adj.fold_revoke) ch.v0->fold_revoke_window();   // the verifier confirmed a window whose pool failed
            return false;
        }
        if (adj.windows_increment) ++loan_return_.windows;
        const int R = w.R;
        const int n = w.n;
        ch.rows = R;
        ch.segs = n;
        if (ch.v0->fold_on()) ch.ticket = ch.v0->fold_ticket();
        if (!w.piped) measure_link(w.chain);
        bt_run += std::chrono::duration<double, std::milli>(Clock::now() - w.w0).count();
        ++bt_windows;
        bt_rows += R;
        last_window_end_ = Clock::now();
        return true;
    }
#endif
    const bool rang = !w.piped || !(ch.v0->zero_doorbell() && ch.v1->zero_doorbell());   // a piped window that rang the host
    if (!ok || (rang && drive.d.failed)) {
        if (rang && drive.d.failed && drive.d.fail) e = drive.d.fail;
        if (rang && drive.d.failed) ch.v0->fold_revoke_window();   // the verifier confirmed a window whose pool failed
        return false;
    }
    if (loan_return_.state.active()) ++loan_return_.windows;
    const int R = w.R;
    const int n = w.n;
    ch.rows = R;
    ch.segs = n;
    if (ch.v0->fold_on()) ch.ticket = ch.v0->fold_ticket();
    if (!w.piped) measure_link(w.chain);
    bt_run += std::chrono::duration<double, std::milli>(Clock::now() - w.w0).count();
    ++bt_windows;
    bt_rows += R;
    last_window_end_ = Clock::now();
    return true;
}

void Engine::measure_link(int c) {
    const std::vector<int32_t>& fg = drive.d.fetch_groups;
    basalt::core::Verifier& cv = *chain(c).v0;
    if (o.reproducible || fg.empty() || chain(c).rows <= (cv.dm_rows() > 0 ? cv.dm_rows() : basalt::kernels::kVerifyHostPlanRows)) return;   // only the host-planned windows copy inline
    std::vector<unsigned long long> st;
    if (!cv.link_stamps(st)) return;
    const auto& lay = basalt::kernels::cpu::expert_layout();
    double bytes = 0.0, ns = 0.0;
    for (size_t l = 0; l < fg.size() && 2 * l + 1 < st.size(); ++l) {
        if (fg[l] <= 0 || st[2 * l] == 0 || st[2 * l + 1] <= st[2 * l]) continue;
        bytes += (double) fg[l] * (double) lay.blob_bytes((int64_t) l);
        ns += (double) (st[2 * l + 1] - st[2 * l]);
    }
    if (bytes < 24e6 || ns <= 0.0) return;   // a few blobs: the copy's launch is most of its time
    const double rate = bytes / ns;           // bytes a ns = GB/s
    link_gbps_ = link_n_ == 0 ? rate : link_gbps_ + 0.05 * (rate - link_gbps_);
    ++link_n_;
    drive.d.bus_gbps = link_gbps_;
}

// The last window's commit, when it ran beside the drafts, lands (once).
bool Engine::commit_settle(std::string& e) {
    return commit_settle(0, e) && commit_settle(1, e);
}

bool Engine::commit_settle(int c, std::string& e) {
    Chain& ch = chain(c);
    if (!ch.commit_open) return true;
    ch.commit_open = false;
    const Clock::time_point c0 = Clock::now();
    const bool ok = ch.v0->commit_slots_end(e);
    if (!ok && df_on) df_settle_failed_gen_ = dflash2.launch_gen();
    bt_commit += std::chrono::duration<double, std::milli>(Clock::now() - c0).count();
    return ok;
}

bool Engine::window_parts(basalt::core::WindowParts& p) const {
    // both chains' stages: the dedup guards against the two chains overlapping or a chain cycling (ver_same can be
    // its own next with split_same), so no Verifier is summed twice and a cycle stops the walk instead of looping
    const basalt::core::Verifier* seen[16];
    int n_seen = 0;
    const auto add = [&](const basalt::core::Verifier* v) {
        for (int i = 0; i < n_seen; ++i) {
            if (seen[i] == v) return false;
        }
        if (n_seen == 16) return false;
        seen[n_seen++] = v;
        p.gpu_wait_ms += v->ms_wait;
        p.cpu_offload_ms += v->ms_pool;
        p.host_ms += v->ms_host;
        p.launch_ms += v->ms_launch;
        return true;
    };
    for (const basalt::core::Verifier* v = &ver; v != nullptr && add(v); v = v->next_stage()) {}
    for (const basalt::core::Verifier* v = &ver_b; v != nullptr && add(v); v = v->next_stage()) {}
    // the side time is not the verifier chains' own: take it from the shared clock's side totals so the gap lines
    // show measured side time instead of 0
    const basalt::core::window_clock::Totals w = basalt::core::window_clock::read();
    p.side_gpu_wait_ms = (double) w.side_gpu_wait / 1e6;
    p.side_cpu_ms = (double) w.side_cpu / 1e6;
    return true;
}

}  // namespace basalt::models::qwen4exp::serve
