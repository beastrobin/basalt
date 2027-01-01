// src/models/glm5next/session.cpp - one glm5-next conversation's state: the three caches, a CUDA stream and the
// logits buffer, and the forward pass the session runs a request through.
//
// The session owns the caches and the logits; the per-window scratch belongs to the forward pass it builds on first
// use, so a pack the pass cannot run still loads and says so when a request arrives.
#include "basalt/core/mf67_69_glm_host.hpp"
#include "models/glm5next/kernels/cell_expand.hpp"
#include "models/glm5next/kernels/mla_sparse.hpp"
#include "models/glm5next/session.hpp"

#include "basalt/log.hpp"
#include "basalt/core/expert_tier.hpp"          // lend(), the card room a window borrows back from the tier's copies
#include "basalt/core/tier_reports.hpp"
#include "basalt/program/expert_spill.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/core/device_copy.hpp"          // device_copy, a parked conversation's cells
#include "basalt/core/cell_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"         // gpu_mem_info, the card room a window is sized from
#include "basalt/core/conversation_cache.hpp"   // ConversationKv, what a parked conversation keeps by position
#include "basalt/core/checkpoint_regions.hpp"   // RunningState
#include "basalt/core/mf8_glm5next_session.hpp"  // MF8: the GLM5Next session memory / cache planning in pure Blood
#include "basalt/core/mf33_glm5next_session_lifecycle.hpp"  // MF33: the GLM5Next session host lifecycle in pure Blood
#include "basalt/core/mf37_glm5next_host_scheduling_metadata.hpp"  // MF37: the GLM5Next session host scheduling / metadata lifecycle in pure Blood
#include "basalt/kernels/sampler.hpp"
#include "models/glm5next/forward.hpp"
#include "models/glm5next/model.hpp"
#include "models/glm5next/prefill_plan.hpp"
#include "models/glm5next/prompt_moe.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <cstdio>
#include <limits>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

namespace basalt::models::glm5next {
namespace gh = basalt::core::mf67_69;


GlmSession::GlmSession(GlmModel& model, const CacheDims& dims, uint64_t context, int n_seq, std::string& err)
    : model_(model), device_(model.device()), dims_(dims), context_(context), n_seq_(n_seq), n_vocab_(model.desc().n_vocab) {
    // The CUDA result is named rather than interpreted: the session builds right after the tiers have committed
    // their host pins, so a failure deferred from that phase surfaces at the next checked call (#2733, #2350) and
    // reads as a stream or memory problem only because the code is dropped.
    const cudaError_t e_stream = cudaStreamCreate(&stream_);
    if (e_stream != cudaSuccess) {
        int at = -1;
        if (cudaGetDevice(&at) != cudaSuccess) at = -1;   // the card the call ran on; unknown if that query failed
        err = std::string("glm5next session: cannot create CUDA stream: ") + cudaGetErrorString(e_stream) +
              " (code " + std::to_string((int) e_stream) + "), current device " + std::to_string(at) +
              ", model device " + std::to_string(device_);
        return;
    }
    if (!caches_.alloc(dims, context, n_seq, err)) return;
    const size_t n_logits = (size_t) n_vocab_;
    const cudaError_t e_logits = cudaMalloc(reinterpret_cast<void**>(&logits_), n_logits * sizeof(float));
    if (e_logits != cudaSuccess) {
        err = std::string("glm5next session: the logits allocation was refused: ") + cudaGetErrorString(e_logits) +
              " (code " + std::to_string((int) e_logits) + ")";
        return;
    }
    const cudaError_t e_pick = cudaMalloc(reinterpret_cast<void**>(&pick_), (size_t) kExpertRows * sizeof(int32_t));
    if (e_pick != cudaSuccess) {
        err = std::string("glm5next session: the sampled pick allocation was refused: ") +
              cudaGetErrorString(e_pick) + " (code " + std::to_string((int) e_pick) + ")";
        return;
    }
    basalt::log::info("basalt glm5next session", "context=%llu n_seq=%d caches=%llu bytes", (unsigned long long) context,
                      n_seq, (unsigned long long) caches_.bytes());
}

GlmSession::~GlmSession() {
    forward_.reset();   // the pass queues on this session's stream, so it goes before the stream does
    if (logits_) cudaFree(logits_);
    if (pick_) cudaFree(pick_);
    if (d_bias_) cudaFree(d_bias_);
    if (d_resample_bias_) cudaFree(d_resample_bias_);
    if (d_mask_) cudaFree(d_mask_);
    if (stream_) cudaStreamDestroy(stream_);
    caches_.free();
}

GlmForward* GlmSession::forward(std::string& err) {
    if (fwd_err_.size()) { err = fwd_err_; return nullptr; }
    if (!forward_) {
        std::string e;
        auto f = std::make_unique<GlmForward>(*this, e);
        if (!e.empty()) { fwd_err_ = e; err = e; return nullptr; }
        forward_ = std::move(f);
    }
    return forward_.get();
}

namespace {
/// The scratch the sparse attention adds per row it reads: the one part of a window's cost the plan cannot size, because
/// the number belongs to that kernel (the contract prefill_plan.hpp spells out). A window reads its attention
/// prefillp::kMlaRows rows at a time, so its workspace grows with the window up to that many rows and then stays.
uint64_t mla_scratch_units(const Geometry& g, uint64_t context) {
    const int kp = g.kpool > 0 ? g.kpool : 1;
    // MF37: the mla_scratch_units n_top in pure Blood under BLOOD_MF37_GLM5NEXT_HOST_SCHEDULING_METADATA (mode 0): kp =
    // kpool > 0 ? kpool : 1; n_top = max(1, min(context / kp, idx_top_k / kp)). When blood Ok, the blood n_top is used
    // (pure Blood output actually consumed); else stock.
    int n_top = std::max(1, std::min((int) (context / (uint64_t) kp), g.idx_top_k / kp));
#ifdef BLOOD_MF37_GLM5NEXT_HOST_SCHEDULING_METADATA
    if (basalt::core::mf37::blood_mf37_enabled()) {
        auto nt = basalt::core::mf37::blood_mla_scratch_units_n_top((int64_t) g.kpool, context, (int64_t) g.idx_top_k);
        if (basalt::core::mf37::last_status() == basalt::core::mf37::Mf37Status::Ok)
            n_top = (int) nt;
    }
#endif
    return mla_sparse_workspace_floats(1, g.n_head, cell_expand_n_sel(g.kpool, n_top, true));
}

/// The scratch a window of `tokens` takes beside window_units: the sparse attention's workspace for the rows one read
/// covers, and the KDA runs' rows. Both stop growing at their run's length.
uint64_t fixed_units(const Geometry& g, uint64_t context, int tokens) {
    // MF37: the fixed_units in pure Blood under BLOOD_MF37_GLM5NEXT_HOST_SCHEDULING_METADATA (mode 1): mla_scratch_units_val
    // * min(tokens, kMlaRows) + kda_units_val. When blood Ok, the blood fixed_units is used (pure Blood output actually
    // consumed); else stock.
#ifdef BLOOD_MF37_GLM5NEXT_HOST_SCHEDULING_METADATA
    if (basalt::core::mf37::blood_mf37_enabled()) {
        auto fu = basalt::core::mf37::blood_fixed_units(mla_scratch_units(g, context), (uint64_t) tokens,
                (uint64_t) prefillp::kMlaRows, prefillp::kda_units(g, tokens));
        if (basalt::core::mf37::last_status() == basalt::core::mf37::Mf37Status::Ok)
            return fu;
    }
#endif
    return mla_scratch_units(g, context) * (uint64_t) std::min(tokens, prefillp::kMlaRows) + prefillp::kda_units(g, tokens);
}

/// The longest window `avail` bytes carry, those included: a window past both runs pays them in full, a shorter one
/// is sized as though they grew with it, which over-books it.
int fit_window(const Geometry& g, uint64_t context, uint64_t avail) {
    const int run = std::max(prefillp::kMlaRows, prefillp::kKdaRows);
    const uint64_t full = 4ull * fixed_units(g, context, run);
    const uint64_t per_token = (fixed_units(g, context, run) + (uint64_t) run - 1) / (uint64_t) run;
    // MF37: the fit_window in pure Blood under BLOOD_MF37_GLM5NEXT_HOST_SCHEDULING_METADATA (mode 2): run = max(kMlaRows,
    // kKdaRows); full = 4 * fixed_units_run; if (avail > full && max_chunk_val_a >= run) return max_chunk_val_a; return
    // max_chunk_val_b. When blood Ok, the blood fit_window is used (pure Blood output actually consumed); else stock. The
    // max_chunk_val_a / max_chunk_val_b are the prefillp::max_chunk results the caller passes.
    const int max_chunk_val_a = prefillp::max_chunk(g, context, avail > full ? avail - full : 0);
    const int max_chunk_val_b = prefillp::max_chunk(g, context, avail, per_token);
#ifdef BLOOD_MF37_GLM5NEXT_HOST_SCHEDULING_METADATA
    if (basalt::core::mf37::blood_mf37_enabled()) {
        auto fw = basalt::core::mf37::blood_fit_window((uint64_t) fixed_units(g, context, run), avail,
                (uint64_t) prefillp::kMlaRows, (uint64_t) prefillp::kKdaRows, (uint64_t) max_chunk_val_a, (uint64_t) max_chunk_val_b);
        if (basalt::core::mf37::last_status() == basalt::core::mf37::Mf37Status::Ok)
            return (int) fw;
    }
#endif
    if (avail > full) {
        const int cap = prefillp::max_chunk(g, context, avail - full);
        if (cap >= run) return cap;
    }
    return prefillp::max_chunk(g, context, avail, per_token);
}

/// The bytes a window of `tokens` takes, those included.
uint64_t window_cost(const Geometry& g, uint64_t context, int tokens) {
    // MF37: the window_cost in pure Blood under BLOOD_MF37_GLM5NEXT_HOST_SCHEDULING_METADATA (mode 3): window_bytes_val + 4
    // * fixed_units_val. When blood Ok, the blood window_cost is used (pure Blood output actually consumed); else stock.
#ifdef BLOOD_MF37_GLM5NEXT_HOST_SCHEDULING_METADATA
    if (basalt::core::mf37::blood_mf37_enabled()) {
        auto wc = basalt::core::mf37::blood_window_cost(prefillp::window_bytes(g, context, tokens), fixed_units(g, context, tokens));
        if (basalt::core::mf37::last_status() == basalt::core::mf37::Mf37Status::Ok)
            return wc;
    }
#endif
    return prefillp::window_bytes(g, context, tokens) + 4ull * fixed_units(g, context, tokens);
}
}  // namespace

/// A window the free device memory cannot carry is refused with the number that would fit, rather than failing inside
/// cudaMalloc halfway through a request. The caches are already allocated, so what is free now is what a window has,
/// less what the pass holds outside one - the memory plan() made the expert tier promise to leave (model.cpp). Two
/// things already on the card are not spent: the window scratch the pass holds now, which a resize frees before it
/// allocates the new one, and the part of the pass's footprint it has already taken, which `free` has paid for once.
/// When something else spent the room anyway, the tier's card copies are the room to ask for: `lend` gives up the
/// fewest slots, and a tier without a segmented arena gives up the slots beside it.
int GlmSession::window_cap() {
    const Geometry& g = model_.geo();
    const uint64_t held = forward_ ? forward_->held_bytes() : 0, own_all = model_.footprint_bytes();
    const uint64_t own = own_all > held ? own_all - held : 0;
    const uint64_t scratch = forward_ ? forward_->scratch_units() * 4ull : 0;
    // One token's worth of window, the plan's own cost plus the attention's workspace, and the margin the plan leaves.
    const uint64_t one = window_cost(g, context_, 1);
    for (int pass = 0;; ++pass) {
        size_t free_now = 0, total_bytes = 0;
        if (basalt::core::gpu_mem_info(&free_now, &total_bytes) != cudaSuccess) return std::numeric_limits<int>::max();
        const uint64_t free_bytes = (uint64_t) free_now + scratch;
        const int cap = fit_window(g, context_, free_bytes > own ? free_bytes - own : 0);
        if (cap > 0) return cap;
        if (pass) {
            basalt::log::warn("basalt glm5next session",
                              "no window fits: %.0f MiB free, the pass still takes %.0f MiB outside a window and a "
                              "token's window costs %.0f MiB",
                              free_bytes / 1048576.0, own / 1048576.0, one / 1048576.0);
            return 0;
        }
        core::ExpertTier* t = model_.tier();
        if (!t) return 0;
        // MF37: the window_cap need in pure Blood under BLOOD_MF37_GLM5NEXT_HOST_SCHEDULING_METADATA (mode 4): need = own +
        // one + kMargin > free_bytes ? own + one + kMargin - free_bytes : 1. When blood Ok, the blood need is used (pure
        // Blood output actually consumed); else stock.
        uint64_t need = own + one + prefillp::kMargin > free_bytes ? own + one + prefillp::kMargin - free_bytes : 1;
#ifdef BLOOD_MF37_GLM5NEXT_HOST_SCHEDULING_METADATA
        if (basalt::core::mf37::blood_mf37_enabled()) {
            auto nd = basalt::core::mf37::blood_window_cap_need(own, one, prefillp::kMargin, free_bytes);
            if (basalt::core::mf37::last_status() == basalt::core::mf37::Mf37Status::Ok)
                need = nd;
        }
#endif
        lent_ = true;
        if (!t->partial_lend()) {
            t->shrink();
            basalt::log::warn("basalt glm5next session",
                              "%.0f MiB short of a window: the expert tier gives up the card copies beside its arena",
                              need / 1048576.0);
            continue;
        }
        if (!t->lend(need)) {
            basalt::log::warn("basalt glm5next session",
                              "%.0f MiB short of a window, and the expert tier cannot give up that much of its card copies",
                              need / 1048576.0);
            return 0;
        }
        basalt::log::warn("basalt glm5next session",
                          "the expert tier gives up %.0f MiB of card copies so a window fits; fewer experts stay on the card",
                          need / 1048576.0);
    }
}

model::Result GlmSession::check_fits(int n_tokens) {
    // A window the scratch already covers allocates nothing: a decode step after a prompt always runs.
    if (forward_ && n_tokens <= forward_->window_cap()) return {model::Status::Ok, ""};
    const int cap = window_cap();
    // MF37: the check_fits validate in pure Blood under BLOOD_MF37_GLM5NEXT_HOST_SCHEDULING_METADATA (mode 5): n_tokens <=
    // cap -> ok (1); else refused (0). When blood Ok, the blood validate is used (pure Blood output actually consumed); else
    // stock.
    bool fits = n_tokens <= cap;
#ifdef BLOOD_MF37_GLM5NEXT_HOST_SCHEDULING_METADATA
    if (basalt::core::mf37::blood_mf37_enabled()) {
        auto ok = basalt::core::mf37::blood_check_fits_validate((uint64_t) n_tokens, (uint64_t) cap);
        if (basalt::core::mf37::last_status() == basalt::core::mf37::Mf37Status::Ok)
            fits = ok != 0;
    }
#endif
    if (fits) return {model::Status::Ok, ""};
    return {model::Status::Refused,
            "glm5next: a window of " + std::to_string(n_tokens) +
                " tokens does not fit in the free device memory; about " + std::to_string(cap) + " fits right now"};
}

/// The request's per-token biases. Null turns them off, which is what a request without `logit_bias` asks for - and
/// the engine asks on every request, so this has to answer rather than refuse. A bias of -inf bans its token.
model::Result GlmSession::set_logit_bias(const float* bias) {
    uint64_t checked=0;
    if (bias && !gh::scalar(gh::Op::VocabBytes,checked,uint64_t(n_vocab_)))
        return {model::Status::Error,"glm5next: invalid vocabulary size"};
    bias_on_ = bias != nullptr;
    if (!bias_on_) return {};
    const size_t bytes=size_t(checked);
    if (!d_bias_) {
        void* v = nullptr;
        if (cudaMalloc(&v, bytes) != cudaSuccess)
            return {model::Status::Error, "glm5next: out of device memory for a logit bias"};
        d_bias_ = (float*) v;
    }
    // on this session's stream: a plain cudaMemcpy does not order against it, so a draw could read the previous bias
    if (cudaMemcpyAsync(d_bias_, bias, bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
        return {model::Status::Error, "glm5next: the logit bias upload failed"};
    host_bias_.assign(bias, bias + n_vocab_);
    return {};
}

/// One row of the last window, drawn again under the grammar's mask. The row's logits are where the window's own pick
/// came from - the session's buffer for a single row, the pass's row rows otherwise - and the sampler settings are the
/// window's, so the mask is the only thing that changes.
model::Result GlmSession::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    // The pass has to exist already: a window is the only thing that leaves logits worth drawing from again.
    if (!forward_) return {model::Status::Error, "glm5next: no window has run, so there is nothing to draw again"};
    std::string err;
    GlmForward* f = forward(err);
    if (!f) return {model::Status::Error, err};
    const int rows = f->logit_rows();   // 1 when the window's last row went to the session's own buffer
    if (row < 0 || row >= rows)
        return {model::Status::Error, "glm5next: row " + std::to_string(row) +
                                          " is outside the last window's " + std::to_string(rows) + " rows of logits"};
    if (n_vocab_<=0) return {model::Status::Error,"glm5next: invalid vocabulary size"};
    const float* src = rows == 1 ? logits_ : f->row_logits() + (size_t) row * n_vocab_;
    if (allow_mask) {
        uint64_t checked=0;if(!gh::scalar(gh::Op::MaskBytes,checked,uint64_t(n_vocab_)))
            return {model::Status::Error,"glm5next: invalid vocabulary size"};
        const size_t bytes=size_t(checked);
        if (!d_mask_) {
            void* v = nullptr;
            if (cudaMalloc(&v, bytes) != cudaSuccess)
                return {model::Status::Error, "glm5next: out of device memory for a grammar mask"};
            d_mask_ = (uint32_t*) v;
        }
        // on this session's stream, as set_logit_bias does: the draw below reads what this uploads
        if (cudaMemcpyAsync(d_mask_, allow_mask, bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return {model::Status::Error, "glm5next: the grammar mask upload failed"};
    }
    if (bias) {
        uint64_t checked=0;if(!gh::scalar(gh::Op::VocabBytes,checked,uint64_t(n_vocab_)))
            return {model::Status::Error,"glm5next: invalid vocabulary size"};
        const size_t bytes=size_t(checked);
        if (!d_resample_bias_) {
            void* v = nullptr;
            if (cudaMalloc(&v, bytes) != cudaSuccess)
                return {model::Status::Error, "glm5next: out of device memory for a resample bias"};
            d_resample_bias_ = (float*) v;
        }
        if (cudaMemcpyAsync(d_resample_bias_, bias, bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return {model::Status::Error, "glm5next: the resample bias upload failed"};
    }
    kernels::SamplerParams sp = sampling_;
    sp.logit_bias = bias ? d_resample_bias_ : (bias_on_ ? d_bias_ : nullptr);
    sp.allow_mask = allow_mask ? d_mask_ : nullptr;
    sp.counter = draws_++;   // a fresh draw, so the row does not pick what its undrawn draw already picked
    kernels::sample_tokens(src, 1, n_vocab_, nullptr, 0, sp, pick_, stream_);
    int32_t got = -1;
    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(stream_) != cudaSuccess ||
        cudaMemcpy(&got, pick_, sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, "glm5next: the masked draw failed"};
    token = got;
    return {};
}

/// Whether this session drafts at all. `--spec` is asked first; then the block, the shared indexer and the tier are the
/// model's answer; whether the pass could build itself around them is the forward's, and `draft_begin` asks it there.
int GlmSession::max_window() const {
    if (!model_.wide_windows_asked()) return 1;   // --spec governs the window, as it does for every drafter
    const Geometry& g = model_.geo();
    // MF33: the max_window in pure Blood under BLOOD_MF33_GLM5NEXT_SESSION_LIFECYCLE (mode 0): wide_windows_asked ?
    // (nextn > 0 && index_share_mtp ? 2 : 1) : 1. When blood Ok, the blood result is used (Astra P1 lesson: returned
    // value used not discarded); else stock.
#ifdef BLOOD_MF33_GLM5NEXT_SESSION_LIFECYCLE
    if (basalt::core::mf33::blood_mf33_enabled()) {
        auto mw = basalt::core::mf33::blood_max_window(true, (int64_t) g.nextn, g.index_share_mtp);
        if (basalt::core::mf33::last_status() == basalt::core::mf33::Mf33Status::Ok)
            return (int) mw;
    }
#endif
    // The tier of the block's own experts is not asked for here: without it `draft_begin` says the block cannot draft,
    // which the generate loop takes as a window of one row, and an oracle's tokens need no tier at all.
    return g.nextn > 0 && g.index_share_mtp ? 2 : 1;
}

model::ModelSession::ExpertCounts GlmSession::expert_counts() const {
    // The tier counts from the first lookup it served, so these are totals: the serve layer deltas them against what
    // it read when the request started. The drafter's tier is not folded in - the same choice the deepseek41 and
    // hy4flash sessions make - because a draft is one row, and its experts would blur the per-request split.
    core::ExpertTier* const t = model_.tier();
    return core::tier_counts({&t, 1});
}

std::vector<model::ModelSession::CardExperts> GlmSession::experts_by_card() const {
    // One line per card the tier keeps a card arena on: the main card and, with `--gpu-mode peer`, each second card.
    // The drafter's tier keeps arenas of its own and is not folded in, as in the deepseek41 and hy4flash sessions,
    // which report the one tier their sessions have.
    core::ExpertTier* const t = model_.tier();
    return core::tier_cards({&t, 1});
}

bool GlmSession::expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    core::ExpertTier* const t = model_.tier();
    return core::tier_map({&t, 1}, total, homes, routed);
}

std::string GlmSession::info_words() const {
    const std::string kv = "kv=f32";   // cache_buf.hpp: every cache is float
    core::ExpertTier* const tiers[] = {model_.tier(), model_.draft_tier()};
    const std::string words = core::tier_info_words(tiers, kv);
    return words.empty() ? kv + " " + program::spill_words({}) : words;
}

model::Result GlmSession::draft_begin(int32_t anchor, int64_t pos, int n) {
    draft_ready_ = false;
    // MF33: the draft_begin guard in pure Blood under BLOOD_MF33_GLM5NEXT_SESSION_LIFECYCLE (mode 1): max_window < 2 ||
    // n < 1 -> return (no draft); else proceed. When blood Ok, the blood guard is used (Astra P1 lesson).
#ifdef BLOOD_MF33_GLM5NEXT_SESSION_LIFECYCLE
    if (basalt::core::mf33::blood_mf33_enabled()) {
        auto guard = basalt::core::mf33::blood_draft_begin_guard((uint64_t) max_window(), (int64_t) n);
        if (basalt::core::mf33::last_status() == basalt::core::mf33::Mf33Status::Ok && guard == 1)
            return {};
    }
#endif
    if (max_window() < 2 || n < 1) return {};
    std::string err;
    GlmForward* f = forward(err);
    if (!f) return {model::Status::Error, err};
    if (!f->drafts())
        return {model::Status::NotImplemented, "glm5next: this pack's next-n block cannot run as a drafter"};
    // A new conversation has no predecessor hidden until its first window runs.
    if (!f->draft_ready(pos)) return {};
    int32_t id = -1;
    float conf = 0.f;
    if (!f->draft(anchor, pos, id, conf, err)) return {model::Status::Error, err};
    draft_id_ = id;
    draft_conf_ = conf;
    draft_ready_ = true;
    return {};
}

model::Result GlmSession::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) {
    n = 0;
    // MF33: the draft_end n in pure Blood under BLOOD_MF33_GLM5NEXT_SESSION_LIFECYCLE (mode 2): draft_ready ? min(max_n,
    // 1) : 0 (one next-n block, one draft). When blood Ok, the blood n is used (Astra P1 lesson).
#ifdef BLOOD_MF33_GLM5NEXT_SESSION_LIFECYCLE
    if (basalt::core::mf33::blood_mf33_enabled()) {
        auto n_b = basalt::core::mf33::blood_draft_end_n(draft_ready_, (int64_t) max_n);
        if (basalt::core::mf33::last_status() == basalt::core::mf33::Mf33Status::Ok)
            n = (int) n_b;
    }
#endif
    if (n == 0) {
        if (!draft_ready_) return {};   // draft_begin refused, or never came: no drafts, nothing to verify
        n = std::min(max_n, 1);         // blood gave n == 0 but draft_ready_ is true (max_n <= 0): stock min(max_n, 1)
    }         // one next-n block, one draft
    if (n > 0) {
        ids[0] = draft_id_;
        if (conf) conf[0] = draft_conf_;
    }
    draft_ready_ = false;
    return {};
}

/// One row of the last window's head logits, the way the deepseek41 session does it: whatever the sampler
/// read, never a recomputed head. The engine reads rows through this for `logprobs=K` and for every row of
/// a ppl-gate window, so a session without it fails those requests with the adapter's "this model keeps no
/// logits" - which is what the GLM gate hit at its first chunk.
model::Result GlmSession::copy_logits(int row, float* out) {
    // The pass has to exist already: the first window creates it, and a window is the only thing that leaves
    // logits worth reading. Without this the call below would build a pass and hand back its empty buffers.
    if (!forward_) return {model::Status::Error, "glm5next: no window has run, so there are no logits to read"};
    std::string err;
    GlmForward* f = forward(err);
    if (!f) return {model::Status::Error, err};
    const int rows = f->logit_rows();   // 1 when the window's last row went to the session's own buffer
    if (row < 0 || row >= rows)
        return {model::Status::Error, "glm5next: row " + std::to_string(row) +
                                          " is outside the last window's " + std::to_string(rows) + " rows of logits"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "glm5next: the logits read could not wait for the window"};
    if (rows == 1) {
        if (cudaMemcpy(out, logits_, (size_t) n_vocab_ * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
            return {model::Status::Error, "glm5next: the head logits copy failed"};
        return {};
    }
    std::vector<float> host((size_t) rows * n_vocab_);
    if (!f->copy_row_logits(host.data(), err)) return {model::Status::Error, err};
    std::memcpy(out, host.data() + (size_t) row * n_vocab_, (size_t) n_vocab_ * sizeof(float));
    return {};
}

/// The pick after the window's last row, or after each of its rows when the engine asks for them one by one - which is
/// how it checks a drafted window's drafts.
model::Result GlmSession::decode_window(const model::DecodeRequest& r) {
    if (r.n_tokens <= 0) return {model::Status::Refused, "glm5next: an empty decode window"};
    if (r.sampling && r.sampling->penalty_last_n > 0) {
        return {model::Status::NotImplemented,
                "glm5next: repetition penalties need the window's token history, which this session does not keep"};
    }
    // One pick per row needs the rows' logits, so their rows all go through the output projection. kExpertRows is the
    // row count the session's own buffers are sized for; no drafter this model runs asks for more.
    const int rows = r.row_tokens ? r.n_tokens : 1;
    if (rows > kExpertRows)
        return {model::Status::Refused,
                "glm5next: a drafted window of " + std::to_string(r.n_tokens) + " rows; at most " +
                    std::to_string(kExpertRows) + " are checked row by row"};
    if (model::Result fit = check_fits(r.n_tokens); !fit.ok()) return fit;
    // Same rule as prefill_chunk: position 0 of a sequence is a new conversation, and the engine keeps this session
    // across them. The tiny pack's pass test runs position 0 twice in one session for exactly this reason. The
    // drafter's kept tail is not part of it: `mtp_keep_row` selects a row by absolute position, and the window this
    // call is about rewrites `mtp_prev_pos_` and the rows with its own tail, so no window can read the tail of the
    // conversation before it - which is why this model needs no `drafter_->reset()` at the place deepseek41 needs one.
    if (r.pos == 0) caches_.reset(0, stream_);
    std::string err;
    GlmForward* f = forward(err);
    if (!f) return {model::Status::Error, err};
    cells_valid_ = std::min(cells_valid_, r.pos);
    if (!f->run(0, r.tokens, r.n_tokens, r.pos, err, rows)) return {model::Status::Error, err};
    cells_valid_ = r.pos + r.n_tokens;
    std::vector<int32_t> picks((size_t) rows, -1);
    const bool sampled = r.sampling && !r.sampling->greedy;
    // What this window samples with, kept for resample_row: a grammar's re-draw repeats the window's own chain, with
    // the mask as its only difference. Without a request's settings the greedy argmax below is what a re-draw repeats.
    sampling_ = r.sampling ? *r.sampling : kernels::SamplerParams{};
    if (!sampled) sampling_.greedy = true;
    if (sampled) {
        // The chain the engine asked for, on each row. The logits and the picks are both device buffers, which is what
        // sample_tokens requires of them.
        kernels::SamplerParams sp = *r.sampling;
        sp.counter = draws_++;
        sp.logit_bias = bias_on_ ? d_bias_ : nullptr;
        kernels::sample_tokens(rows > 1 ? f->row_logits() : logits_, rows, n_vocab_, nullptr, 0, sp, pick_, stream_);
        if (cudaGetLastError() != cudaSuccess ||
            cudaMemcpyAsync(picks.data(), pick_, (size_t) rows * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_) !=
                cudaSuccess ||
            core::window_sync::host_sync(stream_) != cudaSuccess) {
            return {model::Status::Error, "glm5next: the sampled pick failed"};
        }
        // The engine may still want the row's logits; they are only worth copying when it does. A drafted window kept
        // its rows in the pass's own buffer, not the session's single-row one.
        if (r.logits) {
            const float* src = rows == 1 ? logits_ : f->row_logits() + (size_t) (rows - 1) * n_vocab_;
            if (cudaMemcpy(r.logits, src, (size_t) n_vocab_ * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
                return {model::Status::Error, "glm5next: the logits copy failed"};
        }
    } else {
        // Greedy, with the grammar's bias added before the argmax. One host copy holds the rows, the last of them
        // last; `logits` asks for one row only, so the rows land in a buffer of our own and its last one goes over.
        std::vector<float> host;
        float* out = rows == 1 ? r.logits : nullptr;
        if (!out) {
            host.resize((size_t) rows * n_vocab_);
            out = host.data();
        }
        const bool got = rows == 1 ? f->copy_logits(out, err) : f->copy_row_logits(out, err);
        if (!got) return {model::Status::Error, err};
        if (rows > 1 && r.logits)
            std::memcpy(r.logits, out + (size_t) (rows - 1) * n_vocab_, (size_t) n_vocab_ * sizeof(float));
        for (int row_i = 0; row_i < rows; ++row_i) {
            const float* lg = out + (size_t) row_i * n_vocab_;
            int best = 0;
            float best_v = lg[0] + (bias_on_ ? host_bias_[0] : 0.0f);
            for (int v = 1; v < n_vocab_; ++v) {
                const float biased = lg[v] + (bias_on_ ? host_bias_[v] : 0.0f);
                if (biased > best_v) {
                    best_v = biased;
                    best = v;
                }
            }
            picks[(size_t) row_i] = best;
        }
    }
    if (r.row_tokens)
        for (int i = 0; i < rows; ++i) r.row_tokens[i] = picks[(size_t) i];
    if (r.next_token) *r.next_token = picks[(size_t) rows - 1];
    return {model::Status::Ok, ""};
}


// ---- conversations: the KDA state, conv windows and pending indexer window by checkpoint (running_state), the MLA
// latents, the drafter's latents and the indexer's pooled keys by position (save_cells / restore_cells), the way the
// hy4flash session splits its own.

size_t GlmSession::running_bytes() const {
    size_t n = GlmForward::checkpoint_bytes(model_.geo(), context_);
    // MF8: the cache blocks (the KDA state + conv windows + pending indexer window, the state not indexed by position)
    // in pure Blood under BLOOD_MF8_GLM5NEXT_SESSION (mode 3); the drafter's checkpoint_bytes (above) is kept.
#ifdef BLOOD_MF8_GLM5NEXT_SESSION
    if (basalt::core::mf8::blood_mf8_enabled()) {
        auto d = cache_dims(model_.geo());
        uint64_t blocks = basalt::core::mf8::blood_state_restoration_bytes(d.kda_state_elems, d.kda_conv_elems, d.idx_pending_elems, 1);
        if (basalt::core::mf8::last_status() == basalt::core::mf8::Mf8Status::Ok) return n + (size_t) blocks;
    }
#endif
    for (const auto& b : caches_.running_blocks(0)) n += b.second * sizeof(float);
    return n;
}

model::Result GlmSession::running_state(int64_t pos, bool save, core::RunningState& st) {
    // MF33: the running_state pos validate in pure Blood under BLOOD_MF33_GLM5NEXT_SESSION_LIFECYCLE (mode 3): pos < 0 ||
    // pos > context || (save && pos > cells_valid) -> error "glm5next: checkpoint exceeds valid cells" (ec 1); else ok.
    // When blood Ok, the blood validate is used (Astra P1 lesson).
#ifdef BLOOD_MF33_GLM5NEXT_SESSION_LIFECYCLE
    if (basalt::core::mf33::blood_mf33_enabled()) {
        auto v = basalt::core::mf33::blood_running_state_validate(pos, (uint64_t) context_, save, (uint64_t) cells_valid_);
        if (basalt::core::mf33::last_status() == basalt::core::mf33::Mf33Status::Ok && !v.ok)
            return {model::Status::Error, "glm5next: checkpoint exceeds valid cells"};
    }
#endif
    if (pos < 0 || (uint64_t) pos > context_ || (save && pos > cells_valid_))
        return {model::Status::Error, "glm5next: checkpoint exceeds valid cells"};
    std::string err;
    GlmForward* f = forward(err);
    if (!f) return {model::Status::Error, err};
    if (save) {
        if (!f->settle_at(pos, err)) return {model::Status::Error, err};
    }
    st.head.clear();
    st.regions.clear();
    st.peer_regions.clear();
    st.further.clear();
    for (const auto& b : caches_.running_blocks(0)) st.regions.push_back({b.first, b.second * sizeof(float)});
    if (!f->running_state(pos, save, st, err)) return {model::Status::Error, err};
    st.stream = stream_;
    return {};
}

model::Result GlmSession::running_restored(int64_t pos, const uint8_t* head) {
    // MF33: the running_restored pos validate in pure Blood under BLOOD_MF33_GLM5NEXT_SESSION_LIFECYCLE (mode 4): pos < 0
    // || pos > cells_valid -> error "glm5next: checkpoint exceeds valid cells" (ec 1); else ok. When blood Ok, the blood
    // validate is used (Astra P1 lesson).
#ifdef BLOOD_MF33_GLM5NEXT_SESSION_LIFECYCLE
    if (basalt::core::mf33::blood_mf33_enabled()) {
        auto v = basalt::core::mf33::blood_running_restored_validate(pos, (uint64_t) cells_valid_);
        if (basalt::core::mf33::last_status() == basalt::core::mf33::Mf33Status::Ok && !v.ok)
            return {model::Status::Error, "glm5next: checkpoint exceeds valid cells"};
    }
#endif
    if (pos < 0 || pos > cells_valid_) return {model::Status::Error, "glm5next: checkpoint exceeds valid cells"};
    std::string err;
    GlmForward* f = forward(err);
    if (!f || !f->restored(pos, head, err)) {
        cells_valid_ = 0;
        return {model::Status::Error, err};
    }
    cells_valid_ = pos;
    draft_ready_ = false;
    return {};
}

namespace {
constexpr int kCellFormat = 2;   // fp32 rows
/// The pooled rows a conversation of `positions` takes along: the store's count (a pool past the last complete one
/// included), never more than the cache holds.
int64_t pooled_rows_for(const CacheDims& d, uint64_t context, int64_t positions) {
    const int64_t kp = d.kpool > 0 ? d.kpool : 1;
    const int64_t cap = std::max<int64_t>(1, (int64_t) d.n_pools(context));
    // MF37: the pooled_rows_for in pure Blood under BLOOD_MF37_GLM5NEXT_HOST_SCHEDULING_METADATA (mode 6): kp = kpool > 0 ?
    // kpool : 1; cap = max(1, n_pools_val); return min(positions / kp + 1, cap). When blood Ok, the blood pooled_rows is
    // used (pure Blood output actually consumed); else stock.
    int64_t rows = std::min<int64_t>(positions / kp + 1, cap);
#ifdef BLOOD_MF37_GLM5NEXT_HOST_SCHEDULING_METADATA
    if (basalt::core::mf37::blood_mf37_enabled()) {
        auto pr = basalt::core::mf37::blood_pooled_rows_for((int64_t) d.kpool, (uint64_t) positions, (int64_t) d.n_pools(context));
        if (basalt::core::mf37::last_status() == basalt::core::mf37::Mf37Status::Ok)
            rows = (int64_t) pr;
    }
#endif
    return rows;
}
}  // namespace

size_t GlmSession::cells_bytes(int64_t positions) const {
    const CacheDims& d = caches_.dims();
    // MF33: the cells_bytes in pure Blood under BLOOD_MF33_GLM5NEXT_SESSION_LIFECYCLE (mode 5): lat = positions *
    // kv_lora * 4; pool = (positions / max(1, kpool) + 1) * idx_dim * 4; return n_mla * (lat + pool) + n_mla_draft * lat
    // (the positional cells: the MLA latents + the indexer's pooled keys + the drafter's latents; kCellFormat = 2 = fp32;
    // sizeof(float) = 4). When blood Ok, the blood bytes are used (Astra P1 lesson).
#ifdef BLOOD_MF33_GLM5NEXT_SESSION_LIFECYCLE
    if (basalt::core::mf33::blood_mf33_enabled()) {
        auto bytes = basalt::core::mf33::blood_cells_bytes((uint64_t) positions, (uint64_t) d.kv_lora,
                (uint64_t) d.kpool, (uint64_t) d.idx_dim, (uint64_t) d.n_mla, (uint64_t) d.n_mla_draft);
        if (basalt::core::mf33::last_status() == basalt::core::mf33::Mf33Status::Ok)
            return (size_t) bytes;
    }
#endif
    const size_t lat = (size_t) positions * d.kv_lora * sizeof(float);
    const size_t pool = (size_t) (positions / std::max(1, d.kpool) + 1) * d.idx_dim * sizeof(float);
    return (size_t) d.n_mla * (lat + pool) + (size_t) d.n_mla_draft * lat;
}

int64_t GlmSession::disk_row_cells() const { return std::max(1, caches_.dims().kpool); }

bool GlmSession::can_copy_cells_from(const model::ModelSession& from, int64_t positions) const {
    const auto* src = dynamic_cast<const GlmSession*>(&from);
    // MF33: the can_copy_cells_from validate in pure Blood under BLOOD_MF33_GLM5NEXT_SESSION_LIFECYCLE (mode 6): src null /
    // src == this / &src->model_ != &model_ / device_ != src->device_ / positions < 0 / positions > context / positions >
    // src->cells_valid_ / context_ != src->context_ / n_seq_ != src->n_seq_ / shape mismatch -> false (0); else true (1).
    // When blood Ok, the blood validate is used (Astra P1 lesson); the caches_.context() / latent null checks stay in the
    // stock fallback.
#ifdef BLOOD_MF33_GLM5NEXT_SESSION_LIFECYCLE
    if (basalt::core::mf33::blood_mf33_enabled() && src) {
        const auto& d = caches_.dims();
        const auto& sd = src->caches_.dims();
        bool shape_neq = d.n_kda != sd.n_kda || d.n_mla != sd.n_mla || d.n_idx != sd.n_idx || d.n_head != sd.n_head ||
            d.head_dim != sd.head_dim || d.conv != sd.conv || d.kv_lora != sd.kv_lora || d.idx_dim != sd.idx_dim ||
            d.kpool != sd.kpool || d.n_mla_draft != sd.n_mla_draft;
        auto valid = basalt::core::mf33::blood_can_copy_cells_validate(
                &src->model_ == &model_, device_ != src->device_, positions < 0,
                (uint64_t) positions > context_, positions > src->cells_valid_, context_ != src->context_,
                n_seq_ != src->n_seq_, shape_neq);
        if (basalt::core::mf33::last_status() == basalt::core::mf33::Mf33Status::Ok)
            return valid != 0;
    }
#endif
    if (!src || src == this || &src->model_ != &model_ || device_ != src->device_ || positions < 0 ||
        (uint64_t) positions > context_ || positions > src->cells_valid_ || context_ != src->context_ ||
        n_seq_ != src->n_seq_ || caches_.context() != context_ || src->caches_.context() != context_) return false;
    const auto shape = [](const CacheDims& d) {
        return std::tie(d.n_kda, d.n_mla, d.n_idx, d.n_head, d.head_dim, d.conv,
                        d.kv_lora, d.idx_dim, d.kpool, d.n_mla_draft);
    };
    if (shape(caches_.dims()) != shape(src->caches_.dims())) return false;
    const CacheDims& d = caches_.dims();
    for (int l = 0; l < d.n_mla; ++l)
        if (!caches_.mla_latent(0, l) || !src->caches_.mla_latent(0, l) ||
            !caches_.idx_pooled(0, l) || !src->caches_.idx_pooled(0, l)) return false;
    for (int l = 0; l < d.n_mla_draft; ++l)
        if (!caches_.draft_latent(0, l) || !src->caches_.draft_latent(0, l)) return false;
    return true;
}

model::Result GlmSession::copy_cells_from(model::ModelSession& from, int64_t positions) {
    if (!can_copy_cells_from(from, positions))
        return {model::Status::Refused, "glm5next: incompatible positional cache copy"};
    auto& src = static_cast<GlmSession&>(from);
    const CacheDims& d = caches_.dims();
    core::CellCopyPlan plan;
    plan.add_stream(device_, stream_);
    plan.add_stream(device_, src.stream_);
    for (int l = 0; l < d.n_mla; ++l) {
        plan.rows(caches_.mla_latent(0, l), src.caches_.mla_latent(0, l), (size_t) d.kv_lora * sizeof(float),
                  positions, 0, 0, device_, stream_, src.stream_);
        plan.rows(caches_.idx_pooled(0, l), src.caches_.idx_pooled(0, l), (size_t) d.idx_dim * sizeof(float),
                  pooled_rows_for(d, context_, positions), 0, 0, device_, stream_, src.stream_);
    }
    for (int l = 0; l < d.n_mla_draft; ++l)
        plan.rows(caches_.draft_latent(0, l), src.caches_.draft_latent(0, l), (size_t) d.kv_lora * sizeof(float),
                  positions, 0, 0, device_, stream_, src.stream_);
    std::string err;
    if (!plan.valid(err) || !plan.drain(err)) return {model::Status::Error, err};
    // The constructor backs every positional array for the full context.
    cells_valid_ = 0;
    if (!plan.copy(err)) return {model::Status::Error, err};
    cells_valid_ = positions;
    draft_ready_ = false;
    return {};
}

model::Result GlmSession::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    const CacheDims& d = caches_.dims();
    if (!gh::predicate(gh::Op::Save,uint64_t(positions),context_,uint64_t(cells_valid_)))
        return {model::Status::Error, "glm5next: positions past valid cache cells"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "glm5next: the window before a save failed"};
    kv.clear();
    const size_t rb = (size_t) d.kv_lora * sizeof(float), pb = (size_t) d.idx_dim * sizeof(float);
    const int64_t pools = pooled_rows_for(d, context_, positions);
    const auto down = [&](const float* dev, core::ConversationBuffer& to, size_t bytes) {
        return to.visit(0, bytes, [&](uint8_t* p, size_t n, size_t at) {
            return basalt::core::device_copy(p, (const uint8_t*) dev + at, n, cudaMemcpyDeviceToHost) == cudaSuccess;
        });
    };
    const auto layer = [&](const float* latent, const float* pooled) {
        core::ConversationKv k;
        k.format = kCellFormat;
        k.page_size = 1;
        k.cells = positions;
        k.k.resize_for_overwrite((size_t) positions * rb);
        if (pooled) {
            k.pooled_rows = d.n_pools(context_) ? pools : (positions / std::max(1, d.kpool) + 1);
            k.idx_dim = d.idx_dim;
            k.pooled.resize_for_overwrite((size_t) k.pooled_rows * pb);
            // the rows past the cache's last pool (at the full context, the store's one extra) read as zeros
            const size_t have = (size_t) std::min<int64_t>(k.pooled_rows, pools) * pb;
            if (!down(pooled, k.pooled, have)) return false;
            if (k.pooled.size() > have)
                k.pooled.visit(have, k.pooled.size() - have, [](uint8_t* p, size_t n, size_t) {
                    std::memset(p, 0, n);
                    return true;
                });
        }
        if (!down(latent, k.k, (size_t) positions * rb)) return false;
        kv.push_back(std::move(k));
        return true;
    };
    for (int l = 0; l < d.n_mla; ++l)
        if (!layer(caches_.mla_latent(0, l), caches_.idx_pooled(0, l)))
            return {model::Status::Error, "glm5next: reading a cache back failed"};
    for (int l = 0; l < d.n_mla_draft; ++l)
        if (!layer(caches_.draft_latent(0, l), nullptr))
            return {model::Status::Error, "glm5next: reading the drafter's cache back failed"};
    return {};
}

model::Result GlmSession::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    const CacheDims& d = caches_.dims();
    if (!gh::predicate(gh::Op::Restore,uint64_t(positions),context_)) return {model::Status::Error, "glm5next: positions past the context"};
    if (!gh::predicate(gh::Op::KvCount,kv.size(),uint64_t(d.n_mla),uint64_t(d.n_mla_draft)))
        return {model::Status::Error, "glm5next: a parked conversation has other caches"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "glm5next: the window before a restore failed"};
    const size_t rb = (size_t) d.kv_lora * sizeof(float), pb = (size_t) d.idx_dim * sizeof(float);
    const int64_t pools = pooled_rows_for(d, context_, positions);
    const auto up = [&](float* dev, const core::ConversationBuffer& from, size_t bytes) {
        return from.visit(0, bytes, [&](const uint8_t* p, size_t n, size_t at) {
            return basalt::core::device_copy((uint8_t*) dev + at, p, n, cudaMemcpyHostToDevice) == cudaSuccess;
        });
    };
    cells_valid_ = 0;
    for (size_t i = 0; i < kv.size(); ++i) {
        const bool draft = (int) i >= d.n_mla;
        const core::ConversationKv& k = kv[i];
        const size_t k_bytes = (size_t) positions * rb;
        if (k.format != kCellFormat || k.page_size != 1 || k.cells != positions || k.k.size() < k_bytes ||
            (!draft && (k.idx_dim != d.idx_dim || k.pooled_rows < std::min<int64_t>(positions / std::max(1, d.kpool), pools))))
            return {model::Status::Error, "glm5next: a parked conversation has other caches"};
        float* latent = draft ? caches_.draft_latent(0, (int) i - d.n_mla) : caches_.mla_latent(0, (int) i);
        if (!up(latent, k.k, k_bytes)) return {model::Status::Error, "glm5next: writing a cache back failed"};
        if (!draft) {
            const size_t p_bytes = (size_t) std::min<int64_t>(k.pooled_rows, pools) * pb;
            if (p_bytes > k.pooled.size() || !up(caches_.idx_pooled(0, (int) i), k.pooled, p_bytes))
                return {model::Status::Error, "glm5next: writing a cache back failed"};
        }
    }
    cells_valid_ = positions;
    draft_ready_ = false;
    return {};
}

/// A prompt as one or more windows. The caches keep every layer's state for the whole context, so a window only needs
/// the tokens and the position it starts at: a read longer than the free device memory carries is run in windows of
/// what does fit rather than refused, which is what `prefillp::max_chunk` exists to say. `more` and `rows_after` ask
/// for nothing here for the same reason the caches keep: the next window starts where this one stopped.
model::Result GlmSession::prefill_chunk(const model::PrefillRequest& r) {
    if (!gh::predicate(gh::Op::Positive,uint64_t(r.n_tokens),1)) return {model::Status::Refused, "glm5next: an empty prompt chunk"};
    if (r.pos<0 || uint64_t(r.pos)>context_ || uint64_t(r.n_tokens)>context_-uint64_t(r.pos))
        return {model::Status::Refused,"glm5next: prompt chunk past the context"};
    std::string err;
    GlmForward* f = forward(err);
    if (!f) return {model::Status::Error, err};
    open_ring(f, std::max(r.total_tokens, r.n_tokens));
    const int cap = window_cap();
    if (!gh::predicate(gh::Op::Positive,1,uint64_t(cap)))
        return {model::Status::Refused,
                "glm5next: the free device memory does not carry even one prompt token's window; the glm5next session "
                "log says what the card has left and what the pass needs of it"};
    if (r.n_tokens > cap)
        basalt::log::info("basalt glm5next session", "a %d-token prompt part reads in chunks of %d tokens%s", r.n_tokens, cap,
                          f->prompt_moe() && f->prompt_moe()->ring_on() ? ", its experts through the ring" : "");
    // A prompt starting at position 0 is a new conversation, and the engine keeps this session across them with no
    // checkpoint to restore, so the KDA state and conv window are the one thing that cannot start clean by itself.
    // Carried over, a conversation's first tokens run on the previous one's state; a later part of the same read has
    // pos past 0 and is left alone.
    if (r.pos == 0) {
        caches_.reset(0, stream_);
        // a new conversation may change the topic: the counts that pick the card's victims start again
        if (core::ExpertTier* t = model_.tier()) t->forget_use();
    }
    for (int done = 0; done < r.n_tokens;) {
        const int piece = std::min(cap, r.n_tokens - done);
        cells_valid_ = std::min(cells_valid_, r.pos + done);
        if (!f->run(0, r.tokens + done, piece, r.pos + done, err)) return {model::Status::Error, err};
        cells_valid_ = r.pos + done + piece;
        if (r.progress) r.progress(done + piece);
        // The read ends here and cannot be continued, which is all `stop` asks of a model that finishes a window.
        if (r.stop && r.stop()) return {model::Status::Ok, ""};
        done += piece;
    }
    return {model::Status::Ok, ""};
}

void GlmSession::open_ring(GlmForward* f, int total) {
    PromptMoe* pm = f->prompt_moe();
    if (!pm || pm->ring_on() || total < kRingTokens) return;
    // The ring and the chunk the prompt wants beside it, out of the tier's copies where the card has not that much free:
    // the copies come back when the prompt ends. A tier that cannot lend part of its arena keeps it, and the chunks
    // stage their experts per launch.
    const Geometry& g = model_.geo();
    const uint64_t held = f->held_bytes(), own_all = model_.footprint_bytes();
    const uint64_t own = own_all > held ? own_all - held : 0, scratch = f->scratch_units() * 4ull;
    core::ExpertTier* t = model_.tier();
    if (t && t->partial_lend()) {
        // the longest chunk the prompt can use whose room the tier can give, halving down to the ring's shortest
        for (int want = std::min(total, prefillp::kMaxChunk); want >= kRingTokens; want /= 2) {
            const uint64_t need = pm->ring_bytes() + window_cost(g, context_, want) + own + prefillp::kMargin;
            const int64_t had = t->slots();
            if (t->lend(need > scratch ? need - scratch : 0)) {
                lent_ = lent_ || t->slots() < had;
                break;
            }
        }
    }
    if (!pm->open_ring())
        basalt::log::info("basalt glm5next session", "no room for the expert ring (%.2f GiB): the prompt stages its experts per launch",
                          pm->ring_bytes() / 1073741824.0);
}

void GlmSession::end_prompt() {
    if (forward_ && forward_->prompt_moe()) forward_->prompt_moe()->close_ring();
    if (forward_) forward_->release_wide_window();
    core::ExpertTier* t = model_.tier();
    if (!t) return;
    // what a window borrowed comes back with the experts it held, the most recently used first
    if (lent_) {
        std::string e;
        if (!t->reclaim(e, /*restore=*/true)) basalt::log::warn("basalt glm5next session", "the expert tier stays small: %s", e.c_str());
        lent_ = false;
    }
    t->grow();
}

std::unique_ptr<model::ModelSession> make_session_impl(GlmModel& model, const CacheDims& dims,
                                                       uint64_t context, int n_seq, std::string& err) {
    auto s = std::make_unique<GlmSession>(model, dims, context, n_seq, err);
    // Any allocation failure above leaves err set and a partially built session; the caller treats non-ok err as null.
    if (!err.empty()) return nullptr;
    return s;
}

}  // namespace basalt::models::glm5next
