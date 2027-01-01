#include "run.hpp"
#include "basalt/core/m272_blood_prefill_ahead_handoff.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include <string>
#include <future>

namespace basalt::prefill {
using namespace detail;

int Prefill::Run::Chunk::finish() {
#ifdef BLOOD_M272_PREFILL_AHEAD_HANDOFF
    if (basalt::core::m272::blood_prefill_ahead_handoff_enabled()) {
        // Blood plans the finish state machine (kept / hand-off / callback), the bf16 decision, the hand-off
        // buffer check, the df_tap_slot rotation and the hand_buf toggle from the explicit current state;
        // C executes the actual side effects (the issuer join, the cudaMemcpyAsync / sync, r_widen, the async
        // run_impl, the hand_in_ / df_taps_ assignment) and commits only the legal result. The guard / failure
        // side-effect order matches the stock: ple_land first (immediate return), then the issuer join +
        // wait_issued (return -1 on failure inside the joinable block), then stats+T, then widen.
        if (!ple_land()) return -1;   // a stage that ends before layer 1: the rows land anyway.
        if (issuer.joinable()) {
            issuer.join();
            if (!seq.empty() && !wait_issued(seq.size() - 1)) return -1;
            owner.stats_.ms_experts_host += iss_ms;
            owner.stats_.experts_streamed += iss_streamed;
            owner.stats_.experts_dma += iss_dma;
        }
        owner.stats_.tokens += T;
        const bool need_rows_in = needs_final_rows();
        // phase 1: Blood plans the hand-off preparation (the buffer check, the df_tap_slot rotation, the
        // hand_buf toggle, the async launch). keep_here_p0T is unused here - C calls keep_here(p0 + T) in the
        // stock order (after the widening / progress and the early kept return), not pre-computed.
        const auto fs = basalt::core::m272::blood_finish_state(
            true, false, true, (uint64_t) T, (uint64_t) D, (uint64_t) n, (uint64_t) c0,
            (uint64_t) p0, owner.next_ != nullptr, owner.keep_last_, owner.on_chunk != nullptr,
            owner.on_chunk_needs_rows, owner.keep_here != nullptr, false, (uint64_t) m.hand_rows,
            m.hand[owner.hand_buf_] == nullptr, (uint64_t) m.hand_row_bytes, (uint64_t) owner.hand_buf_,
            owner.df_taps_ring_.empty(), (uint64_t) owner.df_taps_ring_.size(), (uint64_t) owner.df_tap_slot_,
            need_rows_in);
        const bool bf16 = fs.bf16 != 0;
        if (fs.r_widen) r_widen(m.Rb, T * D, m.cs);
        core::progress_at("reading the prompt (batched): finishing the chunk from token", p0);
        const int64_t state = fs.state == 0xFFFFFFFFFFFFFFFFu ? -1 : (int64_t) fs.state;
        if (state == -1) {
            // the hand-off buffer is too small (ple_land / the issuer join already returned on their failures).
            err = "prefill: the layer split's hand-off buffers are too small for the chunk";
            return -1;
        }
        // phase 2 (stock order): the early kept return, then keep_here(p0 + T), then the hand-off, then the
        // callback. keep_here(p0 + T) is called here (not pre-computed), only when next_ && keep_last_.
        if (owner.next_ != nullptr && owner.keep_last_ && c0 + T >= n) return 0;   // early kept.
        if (owner.next_ != nullptr && owner.keep_last_ && owner.keep_here && owner.keep_here(p0 + T)) return 1;   // kept, the run ends.
        if (owner.next_ != nullptr) {
            // hand off to the next card: Blood planned the buffer ok + the df_tap_slot rotation + the toggle.
            float* h = m.hand[owner.hand_buf_];
            if (cudaMemcpyAsync(h, bf16 ? (const void*) m.Rb : (const void*) m.R,
                                (size_t) T * D * (bf16 ? 2 : 4), cudaMemcpyDeviceToHost, m.cs) != cudaSuccess ||
                cudaStreamSynchronize(m.cs) != cudaSuccess) {
                err = std::string("prefill: the layer split's hand-off: ") + cudaGetErrorString(cudaGetLastError());
                return -1;
            }
            if (owner.on_stage_chunk && m.history_busy && !m.sync_history_copy(err)) return -1;
            if (owner.on_stage_chunk && !owner.on_stage_chunk(p0 + T, err)) return -1;
            if (owner.next_run_.valid() && !owner.next_run_.get()) { err = owner.next_err_; return -1; }
            owner.next_err_.clear();
            owner.next_->hand_in_ = h;
            owner.next_->hand_in_bf16_ = bf16;
            owner.next_->single_chunk_ = single_chunk;
            if (!owner.df_layers_.empty() && owner.df_taps_ != nullptr) owner.next_->df_taps_ = owner.df_taps_;
            owner.df_tap_slot_ = (int) fs.df_tap_slot_new;
            owner.next_run_ = std::async(std::launch::async,
                                         [&owner = owner, tok = tokens, cc0 = c0, cT = T, cp0 = p0] {
                                             return owner.next_->run_impl(tok + cc0, cT, cp0, owner.next_err_);
                                         });
            owner.hand_buf_ = (int) fs.hand_buf_new;
            return 0;
        }
        // no next_: the chunk callback (or nothing).
        if (owner.on_chunk || owner.on_stage_chunk) {
            if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
                err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
                return -1;
            }
            if (owner.on_stage_chunk && ss.kv_disk != nullptr && !ss.kv_disk->wait_async_flush(err)) return -1;
            if (m.history_busy && !m.sync_history_copy(err)) return -1;
            if (owner.on_stage_chunk && !owner.on_stage_chunk(p0 + T, err)) return -1;
            if (owner.on_chunk && !owner.on_chunk(owner.on_chunk_needs_rows ? m.R : nullptr, T, p0, err)) return -1;
        }
        return 0;
    }
#endif
    if (!ple_land()) return -1;   // a stage that ends before layer 1: the rows land anyway, the next gather starts
    if (issuer.joinable()) {
        issuer.join();
        if (!seq.empty() && !wait_issued(seq.size() - 1)) return -1;
        owner.stats_.ms_experts_host += iss_ms;
        owner.stats_.experts_streamed += iss_streamed;
        owner.stats_.experts_dma += iss_dma;
    }
    owner.stats_.tokens += T;
    // the rows leave the chunk in FP32: to the chunk callback, or kept for the next run.  A stage that only hands them on sends
    // the BF16 rows it has: half the bytes over both links, and the same bits (the next card would narrow them again)
    const bool need_rows = needs_final_rows();
    const bool bf16 = owner.next_ != nullptr && !owner.keep_last_ && !(owner.on_chunk && owner.on_chunk_needs_rows);
    if (need_rows && !bf16) r_widen(m.Rb, T * D, m.cs);
    core::progress_at("reading the prompt (batched): finishing the chunk from token", p0);
    if (owner.next_ != nullptr && owner.keep_last_ && c0 + T >= n) return 0;   // kept: its later layers run on this card next
    // `keep_here` is a pure split-cutoff predicate evaluated before stream sync (it does not inspect published host KV).
    if (owner.next_ != nullptr && owner.keep_last_ && owner.keep_here && owner.keep_here(p0 + T)) return 1;   // kept, and the run ends with it
    if (owner.next_ != nullptr) {
        if (T > m.hand_rows || m.hand[owner.hand_buf_] == nullptr || m.hand_row_bytes < (size_t) D * (bf16 ? 2 : 4)) {
            err = "prefill: the layer split's hand-off buffers are too small for the chunk";
            return -1;
        }
        // The current hand-off slot was used two chunks ago.
        float* h = m.hand[owner.hand_buf_];
        if (cudaMemcpyAsync(h, bf16 ? (const void*) m.Rb : (const void*) m.R, (size_t) T * D * (bf16 ? 2 : 4), cudaMemcpyDeviceToHost,
                            m.cs) != cudaSuccess ||
            cudaStreamSynchronize(m.cs) != cudaSuccess) {
            err = std::string("prefill: the layer split's hand-off: ") + cudaGetErrorString(cudaGetLastError());
            return -1;
        }
        if (owner.on_stage_chunk && m.history_busy && !m.sync_history_copy(err)) return -1;
        // Wait only for the DIRECT successor's previous chunk. That successor
        // may already have forwarded its older chunk to later GPUs.
        if (owner.on_stage_chunk && !owner.on_stage_chunk(p0 + T, err)) return -1;
        if (owner.next_run_.valid() && !owner.next_run_.get()) { err = owner.next_err_; return -1; }
        owner.next_err_.clear();
        owner.next_->hand_in_ = h;
        owner.next_->hand_in_bf16_ = bf16;
        owner.next_->single_chunk_ = single_chunk;
        if (!owner.df_layers_.empty() && owner.df_taps_ != nullptr) owner.next_->df_taps_ = owner.df_taps_;
        if (!owner.df_taps_ring_.empty()) owner.df_tap_slot_ = (owner.df_tap_slot_ + 1) % owner.df_taps_ring_.size();
        owner.next_run_ = std::async(std::launch::async, [&owner = owner, tokens = tokens, c0 = c0, T = T, p0 = p0] {
            return owner.next_->run_impl(tokens + c0, T, p0, owner.next_err_);
        });
        owner.hand_buf_ ^= 1;
        return 0;   // the last stage reports the chunk (on_chunk)
    }
    if (owner.on_chunk || owner.on_stage_chunk) {
        if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
            err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
            return -1;
        }
        if (owner.on_stage_chunk && ss.kv_disk != nullptr && !ss.kv_disk->wait_async_flush(err)) return -1;
        if (m.history_busy && !m.sync_history_copy(err)) return -1;
        if (owner.on_stage_chunk && !owner.on_stage_chunk(p0 + T, err)) return -1;
        if (owner.on_chunk && !owner.on_chunk(owner.on_chunk_needs_rows ? m.R : nullptr, T, p0, err)) return -1;
    }
    return 0;
}

bool Prefill::Run::Chunk::finish_grouped_async() {
    if (!ple_land()) return false;
    if (issuer.joinable()) {
        issuer.join();
        if (!seq.empty() && !wait_issued(seq.size() - 1)) return false;
        owner.stats_.ms_experts_host += iss_ms;
        owner.stats_.experts_streamed += iss_streamed;
        owner.stats_.experts_dma += iss_dma;
    }
    return true;
}

bool Prefill::Run::Chunk::finish_grouped_step(uint16_t* rb_dst) {
    if (!finish_grouped_async()) return false;
    if (cudaMemcpyAsync(rb_dst, m.Rb, (size_t) T * D * sizeof(uint16_t), cudaMemcpyDeviceToHost, m.cs) != cudaSuccess ||
        cudaStreamSynchronize(m.cs) != cudaSuccess) {
        err = std::string("prefill: saving grouped BF16 residual rows: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

}  // namespace basalt::prefill
