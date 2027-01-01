#include "basalt/core/device.hpp"
#include "basalt/core/device_copy.hpp"
#include "state.hpp"
#include "layout.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/core/host_plan.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <string>
#include <thread>
#include <vector>
#include <memory>
#include "basalt/core/m275_blood_prefill_lifecycle.hpp"

namespace basalt::prefill {
using namespace detail;

// src/models/qwen4exp/prefill/lifecycle.cpp - see include/basalt/models/qwen4exp/prefill/prefill.hpp.
Prefill::Prefill() : impl_(new Impl) {}
Prefill::~Prefill() { release(); }

void Prefill::reset() {
#ifdef BLOOD_M275_PREFILL_LIFECYCLE
    if (basalt::core::m275::blood_prefill_lifecycle_enabled()) {
        // Blood plans the reset transition (release + re-construct: a fresh Impl + stats reset); C executes.
        const auto lt = basalt::core::m275::blood_lifecycle_transition(
            3, impl_ != nullptr, impl_ && impl_->warm.pending, false);
        release();
        if ((lt.actions & 8u) != 0) impl_.reset(new Impl);   // re_construct.
        stats_ = PrefillStats{};
        return;
    }
#endif
    release();
    impl_.reset(new Impl);
    stats_ = PrefillStats{};
}

void Prefill::release() {
    if (!impl_) return;
#ifdef BLOOD_M275_PREFILL_LIFECYCLE
    // M275: Blood plans release()'s cleanup sequence (which resources to free / destroy) from the explicit
    // current state; C executes the actual cudaStreamSynchronize / cudaStreamDestroy / cudaEventDestroy /
    // cudaFreeHost / cudaFree. The flags mirror the resources that exist.
    const bool m275_rel_on = basalt::core::m275::blood_prefill_lifecycle_enabled();
    bool m275_hand0 = false, m275_hand1 = false, m275_copied = false, m275_ple_emb = false, m275_ple_go = false;
    if (m275_rel_on) {
        m275_hand0 = impl_->hand[0] != nullptr; m275_hand1 = impl_->hand[1] != nullptr;
        for (int i = 0; i < RING_MAX; ++i) if (impl_->copied[i] || impl_->used[i]) m275_copied = true;
        m275_ple_emb = impl_->ple_emb_host[0] != nullptr || impl_->ple_emb_host[1] != nullptr;
        m275_ple_go = impl_->ple_copied[0] != nullptr || impl_->ple_copied[1] != nullptr || impl_->ple_go != nullptr;
    }
    const auto m275_rp = m275_rel_on
        ? basalt::core::m275::blood_release_plan(
              impl_->warm.pending, m275_hand0, m275_hand1, m275_copied, m275_ple_emb, m275_ple_go,
              impl_->copy != nullptr, impl_->history_copy != nullptr,
              impl_->stage_available != nullptr || impl_->stage_append_done != nullptr || impl_->history_done != nullptr,
              impl_->grp_host != nullptr, impl_->cpu_rows != nullptr, impl_->cpu_s != nullptr,
              impl_->ahead_ev != nullptr, impl_->guess_host != nullptr, !impl_->owned.empty())
        : basalt::core::m275::ReleasePlanM{};
    // the warm stop: stock release() always stops the warm thread, waits a valid future and clears pending.
    // When env OFF (or the macro OFF) the stock fallback runs unconditionally; when env ON Blood's plan
    // (stop_warm, unconditional) confirms it.
    if (!m275_rel_on || m275_rp.stop_warm != 0) {
#endif
    impl_->warm.stop.store(true, std::memory_order_release);
    if (impl_->warm.fut.valid()) impl_->warm.fut.wait();
    impl_->warm.pending = false;
#ifdef BLOOD_M275_PREFILL_LIFECYCLE
    }
#endif
    const core::OnDevice od(impl_->device);
    // the cleanup blocks: Blood's release_plan flags gate which resources are freed / destroyed; the stock
    // existence checks stay inside each block. When env OFF the stock blocks run unconditionally.
#ifdef BLOOD_M275_PREFILL_LIFECYCLE
    const bool m275_rel = m275_rel_on;
    const auto RP = m275_rp;
    #define M275_DO(flag) (!m275_rel || RP.flag != 0)
#else
    #define M275_DO(flag) true
#endif
    if (M275_DO(sync_streams)) {
        if (impl_->cs) cudaStreamSynchronize(impl_->cs);
        if (impl_->copy) cudaStreamSynchronize(impl_->copy);
        if (impl_->history_copy) cudaStreamSynchronize(impl_->history_copy);
        impl_->history_busy = false;
        if (impl_->cpu_s) cudaStreamSynchronize(impl_->cpu_s);
    }
    impl_->peer_stage.release();
    impl_->stager.reset();
    if (M275_DO(destroy_ring_events)) {
        for (int i = 0; i < RING_MAX; ++i) {
            if (impl_->copied[i]) { cudaEventDestroy(impl_->copied[i]); impl_->copied[i] = nullptr; }
            if (impl_->used[i]) { cudaEventDestroy(impl_->used[i]); impl_->used[i] = nullptr; }
        }
    }
    if (M275_DO(free_hand) || M275_DO(free_ple) || M275_DO(destroy_ple_events)) {
        for (int b = 0; b < 2; ++b) {
            if (M275_DO(free_hand)) free_hand_off_buffer(impl_->hand[b], impl_->hand_pinned[b]);
            if (M275_DO(destroy_ple_events)) {
                if (impl_->ple_copied[b]) { cudaEventDestroy(impl_->ple_copied[b]); impl_->ple_copied[b] = nullptr; }
                if (impl_->ple_go) { cudaEventDestroy(impl_->ple_go); impl_->ple_go = nullptr; }
            }
            if (M275_DO(free_ple)) {
                if (impl_->ple_emb_host[b] && impl_->ple_pageable[b].empty()) cudaFreeHost(impl_->ple_emb_host[b]);
                impl_->ple_emb_host[b] = nullptr;
            }
        }
    }
    if (M275_DO(destroy_copy)) { if (impl_->copy) { cudaStreamDestroy(impl_->copy); impl_->copy = nullptr; } }
    if (M275_DO(destroy_history)) { if (impl_->history_copy) { cudaStreamDestroy(impl_->history_copy); impl_->history_copy = nullptr; } }
    if (M275_DO(destroy_stage_events)) {
        for (cudaEvent_t* ep : {&impl_->stage_available, &impl_->stage_append_done, &impl_->history_done})
            if (*ep) { cudaEventDestroy(*ep); *ep = nullptr; }
    }
    if (M275_DO(free_grp)) { if (impl_->grp_host) { cudaFreeHost(impl_->grp_host); impl_->grp_host = impl_->grp_dev = nullptr; } }
    if (M275_DO(free_cpu_rows)) { if (impl_->cpu_rows) { cudaFreeHost(impl_->cpu_rows); impl_->cpu_rows = nullptr; impl_->cpu_rows_n = 0; } }
    if (M275_DO(destroy_cpu_s)) { if (impl_->cpu_s) { cudaStreamDestroy(impl_->cpu_s); impl_->cpu_s = nullptr; } }
    if (M275_DO(destroy_ahead_ev)) { if (impl_->ahead_ev) { cudaEventDestroy(impl_->ahead_ev); impl_->ahead_ev = nullptr; } }
    if (M275_DO(free_guess)) { if (impl_->guess_host) { cudaFreeHost(impl_->guess_host); impl_->guess_host = impl_->guess_host_dev = nullptr; } }
    if (M275_DO(free_owned)) {
        for (void* p : impl_->owned) cudaFree(p);
        impl_->owned.clear();
    }
    // the dense STQ-Trellis rows live in `owned` above; the fields go with them (init re-scans and re-allocates)
    impl_->has_dense_stq = false;
    impl_->stq_bounds = StqBounds{};
    impl_->stq_scr = basalt::kernels::StqPromptScratch{};
    impl_->stq_out = nullptr;
    impl_->stq_x = nullptr;
    impl_->stq_chunk = 0;
    impl_->yn = nullptr;
    impl_->tok_dev = nullptr;
    impl_->hist = nullptr;
    impl_->ident_table = nullptr;
    impl_->guess_ids = nullptr;
    impl_->guess_w = nullptr;
    impl_->cs = nullptr;
#ifdef BLOOD_M275_PREFILL_LIFECYCLE
    #undef M275_DO
#endif
}

void Prefill::set_session(core::SessionState& ss) {
#ifdef BLOOD_M275_PREFILL_LIFECYCLE
    if (basalt::core::m275::blood_prefill_lifecycle_enabled()) {
        // Blood plans the set_session transition (stop the warm thread, wait, set the session); C executes.
        const auto lt = basalt::core::m275::blood_lifecycle_transition(
            4, impl_ != nullptr, impl_ && impl_->warm.pending, false);
        if ((lt.actions & 1u) != 0) {   // stop_warm.
            impl_->warm.stop.store(true, std::memory_order_release);
            if (impl_->warm.fut.valid()) impl_->warm.fut.wait();
            impl_->warm.stop.store(false, std::memory_order_relaxed);
            impl_->warm.pending = false;
        }
        if ((lt.actions & 16u) != 0) impl_->ss = &ss;   // set_ss.
        return;
    }
#endif
    impl_->warm.stop.store(true, std::memory_order_release);
    if (impl_->warm.fut.valid()) impl_->warm.fut.wait();
    impl_->warm.stop.store(false, std::memory_order_relaxed);
    impl_->warm.pending = false;
    impl_->ss = &ss;
}

void Prefill::set_tp(const kernels::TpSync* sync) {
    impl_->tp_sync = sync;
}

void Prefill::set_tp_ple_share(TpPleShare* share) {
    impl_->tp_ple = share;
}

bool Prefill::init(const core::WeightTable& wt, const core::ModelGeometry& g, core::SessionState& ss,
                   core::ExpertSource* src, const core::ExpertCache* cache, const int32_t* host_res, int64_t chunk,
                   void* stream, std::string& err, void* borrow, uint64_t borrow_bytes) {
    detail::sync_dims(g);
    Impl& m = *impl_;
    m.wt = &wt; m.g = &g; m.ss = &ss; m.src = src; m.cache = cache; m.host_res = host_res;
    m.T = chunk; m.cs = (cudaStream_t) stream; m.stats = &stats_;
#ifdef BLOOD_M275_PREFILL_LIFECYCLE
    // M275: Blood plans init()'s legality (geometry / stage) + which buffers / events to allocate from the
    // explicit current state; C executes the actual cudaMalloc / cudaFreeHost / cudaStream / cudaEvent /
    // stager / gemm / carve and commits only the legal result. Re-entry skips the already-allocated buffers.
    const bool m275_on = basalt::core::m275::blood_prefill_lifecycle_enabled();
    const uint64_t m275_need = 3 * (uint64_t) chunk * K +
                               (uint64_t) (2 * (g.n_expert + g.n_expert / MMQ_GROUP + 2));
    // PLE rows: a stage that runs layer 1. Computed from the EFFECTIVE stage_le_ (the -1 default expanded to
    // n_layers), not the raw stage_le_ which may still be -1 here.
    const int64_t m275_stage_le_eff = stage_le_ < 0 ? (int64_t) g.n_layers : stage_le_;
    const bool m275_ple_cond = stage_lb_ <= 1 && 1 < m275_stage_le_eff;
    // The real KV mode (ss.qsa_states[ss.qsa_primary()]) is NOT read here - the stock reads it late (in the
    // KV-stream block, after geometry / stage + hand-off / tok_dev / stager / grp / PLE / guess), and reading
    // it before the geometry / stage validation would dereference it prematurely (an invalid geometry can
    // leave qsa_states empty). Blood's kv_ident is a placeholder here (kv_mode1 = false); the KV-stream block
    // reads the real mode at the stock point.
    const auto m275_ip = m275_on
        ? basalt::core::m275::blood_init_plan(
              (uint64_t) g.n_embd, (uint64_t) g.hc, (uint64_t) g.hc_lr, g.dense(), (uint64_t) g.n_expert,
              (uint64_t) ss.k, (uint64_t) N, (uint64_t) HC, (uint64_t) LR, (uint64_t) K, stage_le_, stage_lb_,
              (int64_t) g.n_layers, next_ != nullptr, m.hand[0] == nullptr, m.tok_dev == nullptr,
              m.stager == nullptr, (uint64_t) m.grp_n, m275_need, m275_ple_cond,
              m.guess_host == nullptr, false)
        : basalt::core::m275::InitPlanM{};
#endif
    // geometry + stage legality: Blood when env ON, the stock validation when env OFF (or the macro OFF).
#ifdef BLOOD_M275_PREFILL_LIFECYCLE
    if (m275_on) {
        if (!m275_ip.geometry_ok) { err = "prefill: geometry differs from the artifact's"; return false; }
        if (!m275_ip.stage_ok) { err = "prefill: the stage's layer range is wrong"; return false; }
        if (stage_le_ < 0) stage_le_ = (int64_t) m275_ip.stage_le_eff;
    } else
#endif
    {
        if (g.n_embd != N || g.hc != HC || g.hc_lr != LR || (!g.dense() && g.n_expert < 1) || ss.k != K) {
            err = "prefill: geometry differs from the artifact's"; return false;
        }
        if (stage_le_ < 0) stage_le_ = g.n_layers;
        if (stage_lb_ < 0 || stage_lb_ >= stage_le_ || stage_le_ > g.n_layers || (stage_le_ < g.n_layers) != (next_ != nullptr)) {
            err = "prefill: the stage's layer range is wrong";
            return false;
        }
    }
    cudaGetDevice(&m.device);
    // the hand-off: needs_handoff (next_) gates the buffer loop + hand_rows; the loop allocates whichever
    // of hand[0] / hand[1] is missing (re-entry / a grown chunk), and hand_rows is always updated.
#ifdef BLOOD_M275_PREFILL_LIFECYCLE
    const bool m275_needs_handoff = m275_on ? (m275_ip.needs_handoff != 0) : (next_ != nullptr);
#else
    const bool m275_needs_handoff = (next_ != nullptr);
#endif
    if (m275_needs_handoff && m.hand[0] == nullptr) m.hand_row_bytes = (size_t) D * 2;   // a layer split hands its rows on in BF16
    for (int b = 0; m275_needs_handoff && b < 2; ++b)
        if (!m.hand[b] && !alloc_hand_off_buffer(m.hand[b], m.hand_pinned[b], (size_t) chunk * m.hand_row_bytes, b, err)) {
            for (int j = 0; j < b; ++j) free_hand_off_buffer(m.hand[j], m.hand_pinned[j]);
            return false;
        }
    if (m275_needs_handoff) m.hand_rows = std::max(m.hand_rows, chunk);
#ifdef BLOOD_M275_PREFILL_LIFECYCLE
    const bool m275_tok = m275_on ? (m275_ip.tok_dev_alloc != 0) : (m.tok_dev == nullptr);
#else
    const bool m275_tok = (m.tok_dev == nullptr);
#endif
    if (m275_tok) {
        if (const cudaError_t e = cudaMalloc((void**) &m.tok_dev, (size_t) chunk * sizeof(int32_t)); e != cudaSuccess) {
            err = std::string("prefill: the token id buffer (") + cudaGetErrorString(e) + ")";
            return false;
        }
        m.owned.push_back(m.tok_dev);
        m.tok_host.resize((size_t) chunk);
    }
    if (cudaStreamCreateWithFlags(&m.copy, cudaStreamNonBlocking) != cudaSuccess) { err = "prefill: copy stream"; return false; }
    const size_t T = (size_t) chunk;
    m.T_max = chunk;
    m.borrowed = borrow != nullptr;
    bool ok = true;
    // one-time: events, the stager, the host buffers (for the largest chunk), the identity page table
    for (int i = 0; i < RING_MAX; ++i) {
        if (cudaEventCreateWithFlags(&m.copied[i], cudaEventDisableTiming) != cudaSuccess) ok = false;
        if (cudaEventCreateWithFlags(&m.used[i], cudaEventDisableTiming) != cudaSuccess) ok = false;
    }
#ifdef BLOOD_M275_PREFILL_LIFECYCLE
    const bool m275_stager = m275_on ? (m275_ip.stager_init != 0) : (!m.stager && !g.dense());
#else
    const bool m275_stager = (!m.stager && !g.dense());
#endif
    if (m275_stager) {   // (a dense model streams no expert blobs)
        m.stager = std::make_unique<Stager>();
        const int hw = (int) std::thread::hardware_concurrency();
        const int threads = std::max(2, std::min(4, hw / 4));
        if (!m.stager->init((size_t) MAXBLOB(), threads)) ok = false;
    }
    m.steps_host.resize(T * basalt::kernels::kStepCount);
    m.ids_host.resize(T * K); m.slot_host.resize(T * K); m.src_host.resize(T * K); m.cnt.resize(m.g->n_expert); m.off.resize(m.g->n_expert + 1);
    {
        const size_t need = 3 * T * K + (size_t) (2 * (m.g->n_expert + m.g->n_expert / MMQ_GROUP + 2));
#ifdef BLOOD_M275_PREFILL_LIFECYCLE
        const bool m275_grp = m275_on ? (m275_ip.grp_realloc != 0) : (m.grp_n < need);
#else
        const bool m275_grp = (m.grp_n < need);
#endif
        if (m275_grp) {
            if (m.grp_host) cudaFreeHost(m.grp_host);
            m.grp_host = m.grp_dev = nullptr;
            m.grp_n = m.grp_tk = 0;
            void *h = nullptr, *d = nullptr;
            if (cudaHostAlloc(&h, need * 4, cudaHostAllocMapped | (core::peer_portable() ? cudaHostAllocPortable : 0)) == cudaSuccess &&
                cudaHostGetDevicePointer(&d, h, 0) == cudaSuccess) {
                m.grp_host = (int32_t*) h;
                m.grp_dev = (int32_t*) d;
                m.grp_n = need;
                m.grp_tk = T * K;
            } else {                              // the copies, as before
                if (h) cudaFreeHost(h);
                cudaGetLastError();
            }
        }
    }
    // the PLE rows' host buffers, for a stage that runs layer 1
#ifdef BLOOD_M275_PREFILL_LIFECYCLE
    const bool m275_ple = m275_on ? (m275_ip.ple_rows != 0) : (stage_lb_ <= 1 && 1 < stage_le_);
#else
    const bool m275_ple = (stage_lb_ <= 1 && 1 < stage_le_);
#endif
    for (int b = 0; m275_ple && b < 2; ++b) {
        if (!m.ple_emb_host[b] &&
            core::host_alloc((void**) &m.ple_emb_host[b], (size_t) T * N * 4, cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            m.ple_pageable[b].resize(T * N);          // pageable: the upload is staged before it returns
            m.ple_emb_host[b] = m.ple_pageable[b].data();
        }
        if (!m.ple_copied[b] && cudaEventCreateWithFlags(&m.ple_copied[b], cudaEventDisableTiming) != cudaSuccess)
            ok = false;
        if (!m.ple_go && cudaEventCreateWithFlags(&m.ple_go, cudaEventDisableTiming) != cudaSuccess) ok = false;
        m.ple_rows[b].resize(T * basalt::kernels::PLE_N_HEADS);
    }
#ifdef BLOOD_M275_PREFILL_LIFECYCLE
    const bool m275_guess = m275_on ? (m275_ip.guess_alloc != 0) : (m.guess_host == nullptr);
#else
    const bool m275_guess = (m.guess_host == nullptr);
#endif
    if (m275_guess) {   // the routing guess of a chunk below stream_all_min(), outside the loan
        const int64_t rows = std::min<int64_t>(chunk, stream_all_min() - 1) * K;
        void* hd = nullptr;
        bool got = rows > 0 && cudaMalloc((void**) &m.guess_ids, (size_t) rows * 4) == cudaSuccess;
        if (got) m.owned.push_back(m.guess_ids);
        got = got && cudaMalloc((void**) &m.guess_w, (size_t) rows * 4) == cudaSuccess;
        if (got) m.owned.push_back(m.guess_w);
        got = got && cudaHostAlloc((void**) &m.guess_host, (size_t) rows * 4,
                                   cudaHostAllocMapped | (core::peer_portable() ? cudaHostAllocPortable : 0)) == cudaSuccess &&
              cudaHostGetDevicePointer(&hd, m.guess_host, 0) == cudaSuccess;
        if (got) {
            m.guess_host_dev = (int32_t*) hd;
            m.guess_cap = rows;
        } else {
            cudaGetLastError();   // no guess: no copies ahead
        }
        for (int b = 0; b < 2; ++b) m.ahead_slot[b].assign((size_t) m.g->n_expert, -1);
    }
    // the real KV mode is read here (stock order: after geometry / stage + hand-off / tok_dev / stager / grp /
    // PLE / guess), not at the top of init(). Blood's kv_ident (the placeholder init_plan call used
    // kv_mode1 = false) is confirmed against the real mode.
    const bool qs0_kv1 = ss.qsa_states[ss.qsa_primary()].kv_mode == 1;
#ifdef BLOOD_M275_PREFILL_LIFECYCLE
    const bool m275_kv = qs0_kv1;   // the real KV mode gates the identity table (blood's kv_ident placeholder).
#else
    const bool m275_kv = qs0_kv1;
#endif
    if (const auto& qs0 = ss.qsa_states[ss.qsa_primary()]; m275_kv) {   // KV streaming: staging identity table & async copy stream
        if (!m.history_copy && cudaStreamCreateWithFlags(&m.history_copy, cudaStreamNonBlocking) != cudaSuccess) ok = false;
        for (cudaEvent_t* ep : {&m.stage_available, &m.stage_append_done, &m.history_done})
            if (!*ep && cudaEventCreateWithFlags(ep, cudaEventDisableTiming) != cudaSuccess) ok = false;
        m.history_busy = false;
        const core::DeviceRates rates = core::device_rates(m.device);
        if (m.link_gbps <= 0.0 && rates.link_bytes > 0.0) {
            constexpr double kCopyShare = 0.9;   // host-to-device copy share of the driver's link rate (load/helpers)
            m.link_gbps = rates.link_bytes * kCopyShare / 1e9;
        }
        m.card_bw_gbps = rates.mem_bytes / 1e9;
        const int64_t pages = qs0.n_pages;
        std::vector<int32_t> ident((size_t) pages);
        for (int64_t i = 0; i < pages; ++i) ident[(size_t) i] = (int32_t) i;
        if (cudaMalloc((void**) &m.ident_table, ident.size() * 4) != cudaSuccess) {
            m.ident_table = nullptr;
            ok = false;
        } else {
            m.owned.push_back(m.ident_table);
            if (basalt::core::device_copy(m.ident_table, ident.data(), ident.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess)
                ok = false;
        }
    }
    if (!ok) { err = "prefill: host buffers or events for a chunk of " + std::to_string(chunk) + " tokens"; return false; }
    Alloc o;
    o.base = (uint8_t*) borrow;
    o.cap = borrow_bytes;
    o.owned = &m.owned;
    {
        uint16_t* gs = o.take<uint16_t>((size_t) GEMM_SCRATCH, ok);
        void* ws = o.take<uint8_t>(GEMM_WS, ok);
        if (!ok) { err = "prefill: GEMM scratch does not fit"; return false; }
        if (!m.gemm.init_external(stream, gs, GEMM_SCRATCH, ws, GEMM_WS, err)) return false;
    }
    // dense STQ-Trellis (meta.dense_stq): scan this card's weight table before carving so yn (in the shared GDN
    // region), stq_out, stq_x, and stq_scr come from the same Alloc `o` (borrowed loan or owned) as every other
    // prefill buffer and are counted in Prefill::bytes_needed.
    m.stq_bounds = stq_scan(wt, stage_lb_, stage_le_);
    m.has_dense_stq = m.stq_bounds.any;
    m.stq_chunk = m.has_dense_stq ? kStqPromptChunk : 0;
    if (!carve(T, &o)) {
        err = "prefill: device buffers for a chunk of " + std::to_string(chunk) + " tokens do not fit";
        return false;
    }
    if (m.has_dense_stq) basalt::kernels::stq_dense_prepare_device();
    return true;
}

// Every device buffer of a chunk of T tokens, from the Alloc `alloc` (after the GEMM scratch and workspace): `init`
// once, and `relayout` for a request's own chunk.  The order is `bytes_needed`'s.

}  // namespace basalt::prefill
