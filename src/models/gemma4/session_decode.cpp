// src/models/gemma4/session_decode.cpp - a Gemma 4 session's decode windows (its own and a batch's), the sampling calls
// on a window's rows, and the assistant drafter's drafts.
#include "models/gemma4/session_internal.hpp"
#include "models/gemma4/session_lifecycle.hpp"

#include "basalt/core/capture_or_direct.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/core/mf23_gemma4_decode_forward_prompt.hpp"
#include "basalt/core/mf27_gemma4_draft_planning.hpp"

namespace basalt::models::gemma4 {

model::Result Session::decode_window(const model::DecodeRequest& r) {
    // MF23: the decode window validate ext in pure Blood under BLOOD_MF23_GEMMA4_DECODE_FORWARD_PROMPT (mode 0):
    // n_tokens < 1 -> Error "gemma4: an empty window"; pos < 0 || pos > cells_valid -> Error "gemma4: the window
    // starts past valid cells"; stale && pos > 0 -> stale(); pos + n_tokens > context -> Refused "gemma4: the window
    // runs past the context" (beyond MF4's mode 6 decode_window_validate).
#ifdef BLOOD_MF23_GEMMA4_DECODE_FORWARD_PROMPT
    if (basalt::core::mf23::blood_mf23_enabled()) {
        auto v = basalt::core::mf23::blood_decode_window_validate_ext((int64_t) r.n_tokens, (int64_t) r.pos,
                (int64_t) cells_valid_, stale_, (int64_t) m_.context());
        if (basalt::core::mf23::last_status() == basalt::core::mf23::Mf23Status::Ok && !v.ok) {
            if (v.error_code == 1) return {model::Status::Error, "gemma4: an empty window"};
            if (v.error_code == 2) return {model::Status::Error, "gemma4: the window starts past valid cells"};
            if (v.error_code == 3) return stale();
            if (v.error_code == 4) return {model::Status::Refused, "gemma4: the window runs past the context"};
        }
    }
#endif
    if (r.n_tokens < 1) return {model::Status::Error, "gemma4: an empty window"};
    // MF4: the decode-window start validation in pure Blood under BLOOD_MF4_SESSION_LIFECYCLE
    // (mf4_session_lifecycle mode 6): pos < 0 || pos > cells_valid -> 1; stale && pos > 0 -> 2; else 0.
    int dw_e = mf4_decode_window_validate(r.pos, cells_valid_, stale_);
    if (dw_e == 1) return {model::Status::Error, "gemma4: the window starts past valid cells"};
    if (dw_e == 2) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "gemma4: the window runs past the context"};
    if (model::Result b = kv_back(r.pos + r.n_tokens); !b.ok()) return b;
    std::string err;
    cells_valid_ = r.pos;
    stale_ = true;
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    // MF23: the decode window chunks in pure Blood under BLOOD_MF23_GEMMA4_DECODE_FORWARD_PROMPT (mode 1): n_chunks =
    // (n_tokens + kRows - 1) / kRows; last_chunk_rows = n_tokens - (n_chunks - 1) * kRows (the stock keeps the for t0
    // step kRows loop).
    // M322: consume the Blood decode window chunks (n_chunks / last_chunk_rows) on a clean result; the stock
    // ceil-div recompute is the typed fallback (the Blood chunks used to be discarded).
    int n_chunks = 0, last_rows = 0;
    bool chunks_ok = false;
#ifdef BLOOD_MF23_GEMMA4_DECODE_FORWARD_PROMPT
    if (basalt::core::mf23::blood_mf23_enabled()) {
        auto v = basalt::core::mf23::blood_decode_window_chunks((int64_t) r.n_tokens, (int64_t) kRows);
        if (basalt::core::mf23::last_status() == basalt::core::mf23::Mf23Status::Ok) {
            n_chunks = (int) v.n_chunks; last_rows = (int) v.last_chunk_rows; chunks_ok = true;
        }
    }
#endif
    if (!chunks_ok) {
        n_chunks = (r.n_tokens + kRows - 1) / kRows;
        last_rows = r.n_tokens - (n_chunks - 1) * kRows;
    }
    for (int ci = 0; ci < n_chunks; ++ci) {
        const int t0 = ci * kRows;
        const int n = (ci == n_chunks - 1) ? last_rows : kRows;
        const bool last = (ci == n_chunks - 1);
        // MF23: the decode window head in pure Blood under BLOOD_MF23_GEMMA4_DECODE_FORWARD_PROMPT (mode 2): want =
        // row_tokens || (last && (next_token || logits)); head = !want ? 0 : row_tokens ? n : 1.
        // M322: consume the Blood want/head on a clean result; the stock computation is the typed fallback.
        bool want = false; int head = 0; bool head_ok = false;
#ifdef BLOOD_MF23_GEMMA4_DECODE_FORWARD_PROMPT
        if (basalt::core::mf23::blood_mf23_enabled()) {
            auto h = basalt::core::mf23::blood_decode_window_head((int64_t) n, r.row_tokens != nullptr, last,
                    r.next_token != nullptr, r.logits != nullptr);
            if (basalt::core::mf23::last_status() == basalt::core::mf23::Mf23Status::Ok) {
                want = h.want; head = (int) h.head; head_ok = true;
            }
        }
#endif
        if (!head_ok) {
            want = r.row_tokens || (last && (r.next_token || r.logits));
            head = !want ? 0 : r.row_tokens ? n : 1;
        }
        if (!forward(r.tokens + t0, n, r.pos + t0, head, err)) return {model::Status::Error, "gemma4: " + err};
        for (int i = 0; i < n; ++i) hist_.push_back(r.tokens[t0 + i]);
        head_rows_ = head;
        win_pos_ = r.pos + t0;
        win_rows_ = n;
        if (!want) {
            if (TierExperts* ex = m_.experts(); ex && ex->off_card() && !last && core::window_sync::host_sync(stream_) != cudaSuccess)
                return {model::Status::Error, "gemma4: the window failed"};
            continue;
        }
        err.clear();
        const int32_t* p = draw(r, t0, head, err, stream_);
        if (!p) return {model::Status::Error, model::pick_failure_message("gemma4", nullptr, err)};
        if (const cudaError_t se = core::window_sync::host_sync(stream_); se != cudaSuccess)
            return {model::Status::Error, model::pick_failure_message("gemma4", "host sync", {}, cudaGetErrorString(se))};
        if (r.row_tokens) std::copy(p, p + n, r.row_tokens + t0);
        if (last && r.next_token) *r.next_token = p[head - 1];
        if (last && r.logits &&
            core::device_copy(r.logits, logits_ + (size_t) (head - 1) * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
            return {model::Status::Error, "gemma4: copying the logits failed"};
    }
    if (core::window_sync::host_sync(stream_) != cudaSuccess) return {model::Status::Error, "gemma4: the window failed"};
    cells_valid_ = r.pos + r.n_tokens;
    stale_ = false;
    return {};
}

bool Session::batch_reserve(const model::DecodeRequest& r, std::string& err) {
    if (r.pos < 0 || r.pos > cells_valid_) {
        err = "the window starts past valid cells";
        return false;
    }
    if (stale_) {
        err = stale().message;
        return false;
    }
    if (model::Result b = kv_back(r.pos + r.n_tokens); !b.ok()) {
        err = b.message;
        return false;
    }
    return true;
}

bool Session::batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key, std::string& err) {
    if (TierExperts* ex = m_.experts(); ex && !ex->begin_window(v.stream, err)) return false;
    key.push_back((uint64_t) stage(v.w.tokens.data(), v.w.rows, 0, v.w.positions.data()));
    batch_cells_.clear();
    for (int i = 0; i < v.n; ++i)
        batch_cells_.emplace_back(static_cast<Session*>(v.ss[i]), v.reqs[i].pos + v.reqs[i].n_tokens);
    for (int i = 0; i < v.n; ++i) {
        Session& s = *static_cast<Session*>(v.ss[i]);
        s.cells_valid_ = v.reqs[i].pos;
        s.stale_ = true;
    }
    return true;
}

bool Session::batch_end(std::optional<cudaError_t> synced) {
    const bool ok = synced == cudaSuccess;
    for (const auto& [s, end] : batch_cells_) {
        if (ok) s->cells_valid_ = end;
        s->stale_ = !ok;
    }
    batch_cells_.clear();
    return ok;
}

bool Session::batch_forward(const model::BatchView& v, std::string&) {
    view_ = &v;
    body(v.w.rows, v.w.rows, full_keys_of(v.w.max_pos), sh_->blog, nullptr);
    view_ = nullptr;
    return true;
}

void Session::batch_take(const model::BatchView& v, int i) {
    if (TierExperts* ex = m_.experts(); ex && i == 0) {   // once a window, after its launch
        ex->issue_copies();
        ex->end_window(v.w.rows, v.stream);
    }
    const model::DecodeRequest& r = v.reqs[i];
    const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
    const int h = v.head[i];
    const int64_t V = g_.n_vocab;
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    hist_.insert(hist_.end(), r.tokens, r.tokens + r.n_tokens);
    head_rows_ = h;
    win_pos_ = r.pos;
    win_rows_ = r.n_tokens;
    if (tap_)
        cudaMemcpyAsync(tap_, sh_->xn + (size_t) sg.row0 * g_.n_embd, (size_t) sg.rows * g_.n_embd * 4, cudaMemcpyDeviceToDevice,
                        v.stream);
    if (h == 0) return;
    cudaMemcpyAsync(logits_, sh_->blog + (size_t) (sg.row0 + sg.rows - h) * V, (size_t) h * V * 4, cudaMemcpyDeviceToDevice, v.stream);
    if (r.logits) cudaMemcpyAsync(r.logits, logits_ + (size_t) (h - 1) * V, (size_t) V * 4, cudaMemcpyDeviceToHost, v.stream);
}

model::Result Session::set_logit_bias(const float* bias) {
    std::string e;
    if (!draws_.set_bias(bias, stream_, e)) return {model::Status::Error, "gemma4: " + e};
    return {};
}

model::Result Session::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    std::string e;
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "gemma4: the row is not in the last window"};
    int32_t t = 0;
    if (!draws_.redraw(head_rows(), row, sampling_, allow_mask, bias, false, pick_ + 24, &t, e))
        return {model::Status::Error, "gemma4: " + e};
    token = t;
    return {};
}

model::Result Session::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (row0 < 0 || n < 1 || row0 + n > head_rows_) return {model::Status::Error, "gemma4: the session keeps the last window's logits only"};
    float* d_out = lp_ + bk::row_logprobs_scratch_floats(n, g_.n_vocab);
    if (draws_.logprobs(head_rows(), row0, n, picks, top, lp_, d_out, pick_ + 16, out) != core::HeadDraws::Logprobs::ok)
        return {model::Status::Error, "gemma4: the log probabilities failed"};
    return {};
}

// the KV format and the experts' placement (a community row reads both); a dense model has no expert to spill
std::string Session::info_words() const {
    const std::string kv = m_.kv_type() == KvType::F4 ? "kv=nvfp4" : m_.kv_type() == KvType::F8 ? "kv=fp8" : "kv=fp16";
    const std::string room = m_.elastic_room_bytes() > 0
        ? " " + core::kv_room_word(core::LoadProgress::cuda(m_.device()), m_.elastic_room_bytes(), m_.elastic_room_tokens()) : std::string();
    core::ExpertTier* t = m_.tier();
    return (t ? "expert_slots=" + std::to_string(t->gpu_slots()) + " expert_slots_primary=" + std::to_string(t->slots()) +
                    " ram_experts_mib=" + std::to_string(t->ram_bytes() >> 20) + " " + kv + " " + program::spill_words(t->spill())
              : kv + " gpu_weight_bytes=" + std::to_string(m_.weight_bytes() + (m_.embedding_in_ram() ? 0 : m_.embedding_bytes())) +
                    " host_weight_bytes=0 host_embedding_bytes=" + std::to_string(m_.embedding_in_ram() ? m_.embedding_bytes() : 0) + " " +
                    program::spill_words({})) +
           room;   // dense: the weights on the card and the embedding in RAM, as the dense stack reports
}

// A dense pack's weights as the server's map: each layer's projection bytes, all on the one card (a pack with routed
// experts has none: its tier is the expert map's business).
bool Session::weight_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    const std::vector<uint64_t>& bytes = m_.layer_bytes();
    if (m_.tier() != nullptr || bytes.empty()) return false;
    total = 0;
    for (const uint64_t b : bytes) total += (int64_t) b;
    core::weight_map_build(bytes, std::vector<uint8_t>(bytes.size(), (uint8_t) core::ExpertHome::Vram), homes, routed);
    return true;
}

// SLEEP / WAKE: every weight stays on the card, so the session has nothing to lend: ok, no slots, SLEEP goes on to the
// driver, and the off-card doorbell thread parks while asleep.
model::Result Session::set_low_memory(bool low, int64_t&) {
    if (TierExperts* ex = m_.experts(); ex && !low) ex->set_parked(false);
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "gemma4: the session stream failed"};
    if (TierExperts* ex = m_.experts(); ex && low) ex->set_parked(true);
    return {};
}

model::Result Session::copy_logits(int row, float* out) {
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "gemma4: no logits for that row"};
    if (core::device_copy(out, logits_ + (size_t) row * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, "gemma4: copying the logits failed"};
    return {};
}

model::Result Session::set_history(const int32_t* tokens, int64_t n) {
    if (n < 0 || n > m_.context() || (n > 0 && !tokens)) return {model::Status::Error, "gemma4: invalid history"};
    if (n == 0) hist_.clear();
    else hist_.assign(tokens, tokens + n);
    cells_valid_ = std::min(cells_valid_, n);
    return {};
}

model::Result Session::draft_begin(int32_t anchor, int64_t pos, int n) {
    ds_.pending = 0;
    // MF27: the draft_begin clamp in pure Blood under BLOOD_MF27_GEMMA4_DRAFT_PLANNING (mode 0): !has_drafter -> ec 1
    // NotImplemented "gemma4: the pack has no drafter"; n = min(n, kRows - 1); n < 1 || pos < 1 || pos - 1 < win_pos ||
    // pos - 1 >= win_pos + win_rows -> n_out = 0 (no state for the row before, return {}); else n_out = n.
#ifdef BLOOD_MF27_GEMMA4_DRAFT_PLANNING
    if (basalt::core::mf27::blood_mf27_enabled()) {
        auto v = basalt::core::mf27::blood_draft_begin_clamp(m_.drafter() != nullptr, (int64_t) n, (int64_t) kRows,
                pos, (int64_t) win_pos_, (int64_t) win_rows_);
        if (basalt::core::mf27::last_status() == basalt::core::mf27::Mf27Status::Ok) {
            if (v.error_code == 1) return {model::Status::NotImplemented, "gemma4: the pack has no drafter"};
            n = (int) v.n_out;
        }
    }
#endif
    if (!m_.drafter()) return {model::Status::NotImplemented, "gemma4: the pack has no drafter"};
    n = std::min(n, kRows - 1);
    if (n < 1 || pos < 1 || pos - 1 < win_pos_ || pos - 1 >= win_pos_ + win_rows_) return {};   // no state for the row before
    // MF27 mode 1: the fallback is local to each element.
#ifdef BLOOD_MF27_GEMMA4_DRAFT_PLANNING
    for (uint64_t j = 0; j < 3; ++j)
        ds_.io_h[j] = basalt::core::mf27::draft_begin_io_or_stock(
            basalt::core::mf27::blood_mf27_enabled(), pos, anchor, j);
#else
    ds_.io_h[0] = (int32_t) pos;
    ds_.io_h[1] = (int32_t) pos - 1;
    ds_.io_h[2] = anchor;
#endif
    cudaMemcpyAsync(ds_.io, ds_.io_h, 3 * 4, cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(ds_.in + g_.n_embd, tap_ + (size_t) (pos - 1 - win_pos_) * g_.n_embd, (size_t) g_.n_embd * 4,
                    cudaMemcpyDeviceToDevice, stream_);
    std::string err;
    try {
        // MF27 mode 4: the graph takes precedence over direct/nocapture. Stock
        // inserts unseen n before the direct run, then permits capture on later calls.
        auto it = ds_.graphs.find(n);
        const bool has_graph = it != ds_.graphs.end();
        const bool seen_direct = ds_.direct.count(n) != 0;
        const bool nocapture = ds_.nocapture.count(n) != 0;
        uint64_t route = has_graph ? 0u : (!seen_direct || nocapture ? 1u : 2u);
#ifdef BLOOD_MF27_GEMMA4_DRAFT_PLANNING
        route = basalt::core::mf27::draft_graph_route_or_stock(basalt::core::mf27::blood_mf27_enabled(),
                                                             has_graph, seen_direct, nocapture);
#endif
        if (route == 0) {
            if (!it->second.launch(stream_, err)) return {model::Status::Error, "gemma4: the drafter: " + err};
        } else {
            ds_.direct.insert(n);
            if (route == 1) {
                draft_chain(n);
            } else {
                core::CapturedGraph gr;
                const core::CaptureRun ran = core::capture_or_direct(gr, stream_, [&] { draft_chain(n); },
                                                                     [&](std::string& e) { return core::capture_dropped(stream_, e); }, err);
                if (ran == core::CaptureRun::Failed) return {model::Status::Error, "gemma4: the drafter: " + err};
                if (ran == core::CaptureRun::Captured) ds_.graphs.emplace(n, std::move(gr));
                else { ds_.nocapture.insert(n); note_no_graph(); }
            }
        }
    } catch (const std::exception& e) {
        return {model::Status::Error, std::string("gemma4: the drafter: ") + e.what()};
    }
    cudaMemcpyAsync(ds_.io_h + 3, ds_.io + 3, (size_t) n * 4, cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(ds_.lp_h, ds_.lp, (size_t) n * bk::kLogprobStride * 4, cudaMemcpyDeviceToHost, stream_);
    ds_.pending = n;
    return {};
}

model::Result Session::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) {
    n = 0;
    // MF27: the draft_end read in pure Blood under BLOOD_MF27_GEMMA4_DRAFT_PLANNING (mode 3): !has_drafter -> ec 1
    // NotImplemented "gemma4: the pack has no drafter"; pending == 0 -> n_out = 0; n = min(pending, max_n); ids_off = 3
    // + i (ds_.io_h[3 + i]); conf_form = 0 (conf[i] = exp(ds_.lp_h[i * kLogprobStride]), a log probability
    // exponentiated).
#ifdef BLOOD_MF27_GEMMA4_DRAFT_PLANNING
    if (basalt::core::mf27::blood_mf27_enabled()) {
        auto v = basalt::core::mf27::blood_draft_end_read(m_.drafter() != nullptr, (int64_t) ds_.pending, (int64_t) max_n,
                (uint64_t) bk::kLogprobStride, 0);
        if (basalt::core::mf27::last_status() == basalt::core::mf27::Mf27Status::Ok) {
            if (v.error_code == 1) return {model::Status::NotImplemented, "gemma4: the pack has no drafter"};
            n = (int) v.n_out;
        }
    }
#endif
    if (!m_.drafter()) return {model::Status::NotImplemented, "gemma4: the pack has no drafter"};
    if (ds_.pending == 0) return {};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "gemma4: the drafter failed"};
    n = std::min(ds_.pending, max_n);
    for (int i = 0; i < n; ++i) {
        ids[i] = ds_.io_h[3 + i];
        conf[i] = std::exp(ds_.lp_h[(size_t) i * bk::kLogprobStride]);
    }
    ds_.pending = 0;
    return {};
}

}  // namespace basalt::models::gemma4
