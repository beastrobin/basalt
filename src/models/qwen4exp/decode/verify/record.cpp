#include "common.hpp"
#include "record.hpp"
#include "expert_plan.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/core/m290_blood_record_lifecycle.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include <algorithm>
#include <string>

namespace basalt::core {
using namespace verify_detail;

// The decode window's overlap structure (all always on): in windows of 2+ tokens the shared expert's side kernels run
// at the greatest stream priority, so their blocks are scheduled ahead of the routed experts' queued blocks; in windows
// of 1-2 tokens a GDN layer's z projection is forked at that priority beside the qkv projection; the MoE route is
// split (CUDA0's plan and q8_1 rows on the main stream, the ring for the peer card and the CPU pool on a stream of its
// own) with the hc read's router items writing the FFN input's q8_1 rows and the gate/up launch building CUDA0's plan
// itself; the combine runs as the wait kernel's programmatic dependent.  A QSA layer's K, V and the indexer key/query
// run on branches of their own beside the query projection; its block scores skip a window whose selections are all
// the identity; the head's hyper-connection read does every column in one launch; layer 1's PLE takes two launches;
// the attention's merge also writes the output projection's q8_1 rows.  The attention's hc read writes the
// projections' q8_1 rows, and a GDN layer's qkv and z projections are one dense_tc_pair launch.

// ================================ THE WINDOW, AS CAPTURED ================================
//
// The stream is ordered pre(0) | post(0) pre(1) | post(1) pre(2) | ...: each layer's mixer and router, then its
// experts and combine, with the next layer's mixer launched behind them.
bool Verifier::record_window(int T, cudaStream_t cs, std::string& err) {
    WindowRecorder recorder(*this, T, cs, err);
    return recorder.run();
}

bool Verifier::WindowRecorder::run() {
    using namespace basalt::kernels;
    if (!inputs()) return false;
#ifdef BLOOD_M290_RECORD_LIFECYCLE
    // M290: Blood plans the run() lifecycle - fuse_head_gr, the per-layer post / pre order + counts, the
    // lz_open join, the layer split's hand-off copies + the next stage's signal flag, the df_taps_event
    // decision + the terminal. C keeps the pre / post / head calls, the copies, the signal, the events.
    const bool m290_on = basalt::core::m290::blood_record_lifecycle_enabled();
    basalt::core::m290::RunLifecyclePlanM m290_lp{};
    if (m290_on)
        m290_lp = basalt::core::m290::blood_run_lifecycle_plan(
            (uint64_t) T, (uint64_t) g.n_layers, (uint64_t) v_.lb_, (uint64_t) v_.le_,
            v_.head_ != nullptr && v_.head_->loaded(), v_.tp_head_w_ != nullptr, steered(g.n_layers - 1),
            lz_open, v_.batch_rec_, v_.next_ != nullptr,
            v_.next_ != nullptr && v_.next_->m_flag_ != nullptr, v_.df_taps_event() != nullptr,
            v_.df_layers_.empty(),
            std::find(v_.df_layers_.begin(), v_.df_layers_.end(), (int) g.n_layers - 1) != v_.df_layers_.end(),
            cs == v_.cs_, (uint64_t) HC, (uint64_t) N);
    const bool m290_ok = m290_on && m290_lp.ok;
    fuse_head_gr = m290_ok ? m290_lp.fuse_head_gr != 0
        : (v_.le_ == g.n_layers) && ((v_.head_ != nullptr && v_.head_->loaded()) || v_.tp_head_w_ != nullptr) &&
              !steered(g.n_layers - 1);
#else
    fuse_head_gr = (v_.le_ == g.n_layers) &&
                   ((v_.head_ != nullptr && v_.head_->loaded()) || v_.tp_head_w_ != nullptr) &&
                   !steered(g.n_layers - 1);
#endif
    if (!pre(v_.lb_)) return false;
    for (int64_t l = v_.lb_; l < v_.le_; ++l) {
        if (!post(l)) return false;
        if (l + 1 < v_.le_ && !pre(l + 1)) return false;
    }
    if (lz_open) cudaStreamWaitEvent(cs, v_.lz_join_, 0);
    if (v_.le_ < g.n_layers) {   // a layer split's earlier stage: hand the residual on, no head
        float* hout = v_.hand_out_;
#ifdef BLOOD_M290_RECORD_LIFECYCLE
        const uint64_t cR = m290_ok ? m290_lp.copy_R : (uint64_t) T * HC * N;
        const uint64_t cbo = m290_ok ? m290_lp.copy_bo : (uint64_t) T * N;
        const uint64_t cij = m290_ok ? m290_lp.copy_inj2 : (uint64_t) T * HC;
        const bool sig = m290_ok ? m290_lp.signal_flag != 0
                                 : (!v_.batch_rec_ && v_.next_ != nullptr && v_.next_->m_flag_ != nullptr);
#else
        const uint64_t cR = (uint64_t) T * HC * N;
        const uint64_t cbo = (uint64_t) T * N;
        const uint64_t cij = (uint64_t) T * HC;
        const bool sig = (!v_.batch_rec_ && v_.next_ != nullptr && v_.next_->m_flag_ != nullptr);
#endif
        copy_from_mapped(hout, v_.R_, (int64_t) cR, cs);
        copy_from_mapped(hout + (size_t) T * HC * N, v_.bo_, (int64_t) cbo, cs);
        copy_from_mapped(hout + (size_t) T * (HC + 1) * N, v_.inj2_, (int64_t) cij, cs);
        if (sig) signal_flag(v_.next_->m_flag_ + 12, 1, cs);
        return true;
    }
    // the layers are done, so are a solo window's taps: the drafter's commit of its rows may start beside the head
    // (df_taps_event; beside the layers it would slow their full-GPU kernels by as much as it saves)
#ifdef BLOOD_M290_RECORD_LIFECYCLE
    const bool m290_df = m290_ok ? m290_lp.df_taps != 0
        : (v_.df_taps_event() != nullptr && !v_.batch_rec_ && cs == v_.cs_ && !v_.df_layers_.empty() &&
           std::find(v_.df_layers_.begin(), v_.df_layers_.end(), (int) g.n_layers - 1) == v_.df_layers_.end());
#else
    const bool m290_df = (v_.df_taps_event() != nullptr && !v_.batch_rec_ && cs == v_.cs_ && !v_.df_layers_.empty() &&
        std::find(v_.df_layers_.begin(), v_.df_layers_.end(), (int) g.n_layers - 1) == v_.df_layers_.end());
#endif
    if (m290_df) cudaEventRecordWithFlags(v_.df_taps_ev_, cs, cudaEventRecordExternal);
    return head();
}

}  // namespace basalt::core
