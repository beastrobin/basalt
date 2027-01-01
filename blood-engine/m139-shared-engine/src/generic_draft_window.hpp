#pragma once

// Serial generic adapter's bounded, greedy draft/verify loop. Device work and
// state rollback stay in the native ModelSession. No Qwen-specific policy.
#include "basalt/model/adapter.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <string>

namespace basalt::bridge::generic_draft {

enum class Family { None, Gemma4, Mistral5 };
enum class End { Done, Eos, Cancelled, Invalid, DraftBegin, DraftEnd, Verify, Keep };
inline constexpr int kMaxDrafts = 8;

// These counters measure verified work, not merely a draft configuration.
struct Run {
    End end = End::Done;
    model::Status model_status = model::Status::Ok;
    std::string error;
    int64_t emitted = 0, offered = 0, accepted = 0, windows = 0, rows = 0, launches = 0, empty = 0;
    int64_t pos = 0;
};

// Caller has read [0, pos) and ended the prompt. Every request starts with the
// one-row anchor at pos; no draft state from a previous request can be offered.
template<class Session, class Stopped, class Keep, class Emit>
Run generate(Session& session, int32_t anchor, int64_t pos, int64_t max_context, int limit, int drafts,
             int64_t vocab, std::span<const int64_t> eos, Stopped&& stopped, Keep&& commit, Emit&& emit) {
    Run r;
    r.pos = pos;
    auto bad = [&](End end, model::Status status, const char* stage, const std::string& msg) {
        r.end = end;
        r.model_status = status;
        r.error = std::string(stage) + ": " + msg;
        return r;
    };
    auto valid = [&](int32_t id) { return id >= 0 && id < vocab; };
    if (pos < 0 || pos >= max_context || limit < 1 || limit > max_context - pos ||
        drafts < 1 || drafts > kMaxDrafts || !valid(anchor))
        return bad(End::Invalid, model::Status::Error, "generic draft", "invalid request limits");
    const int mw = session.max_window();
    if (mw < 2) return bad(End::Invalid, model::Status::Error, "generic draft", "no native draft window");
    const int cap = std::min(drafts, mw - 1);

    std::array<int32_t, kMaxDrafts + 1> window, picks;
    std::array<float, kMaxDrafts> conf{};
    while (r.emitted < limit) {
        if (stopped()) { r.end = End::Cancelled; return r; }
        window.fill(-1);
        picks.fill(-1);
        window[0] = anchor;
        // Always reserve the anchor row, including the last remaining token.
        // Stock's first row supplies the tap/history that the drafter reads.
        const int want = r.windows == 0 ? 0 : (int) std::min<int64_t>({
            cap, max_context - r.pos - 1, limit - r.emitted - 1
        });
        int n = 0;
        if (want > 0) {
            ++r.launches;
            const auto begin = session.draft_begin(anchor, r.pos, want);
            if (!begin.ok()) return bad(End::DraftBegin, begin.status, "draft_begin", begin.message);
            // Even on cancellation, collect/drain an already-started draft before
            // returning; the next prompt must not inherit async draft writes.
            const auto end = session.draft_end(window.data() + 1, conf.data(), want, n, {});
            if (!end.ok()) return bad(End::DraftEnd, end.status, "draft_end", end.message);
            if (n < 0 || n > want || !std::all_of(window.begin() + 1, window.begin() + 1 + n, valid))
                return bad(End::DraftEnd, model::Status::Error, "draft_end", "invalid draft count or token id");
            if (n == 0) ++r.empty;
            if (stopped()) { r.end = End::Cancelled; return r; }
        }
        model::DecodeRequest req;
        req.tokens = window.data();
        req.n_tokens = 1 + n;
        req.pos = r.pos;
        req.output_remaining = limit - r.emitted;
        // As in stock generate/adapter.cpp's greedy verifier: compare actual
        // picks, rather than force proposal tokens or sample them.
        int tree = -1;
        if (n > 0) {
            req.row_tokens = picks.data();
            req.tree_accepted = &tree;
        } else req.next_token = picks.data();
        const auto verified = session.decode_window(req);
        if (!verified.ok()) return bad(End::Verify, verified.status, "decode_window", verified.message);
        if (tree < -1 || tree > n)
            return bad(End::Verify, model::Status::Error, "decode_window", "invalid accepted count");
        int accepted = tree;
        if (accepted < 0) {
            accepted = 0;
            while (accepted < n && window[accepted + 1] == picks[accepted]) ++accepted;
        }
        int keep = 0;
        bool hit_eos = false;
        for (; keep <= accepted && r.emitted + keep < limit;) {
            const auto token = picks[keep++];
            if (!valid(token)) return bad(End::Verify, model::Status::Error, "decode_window", "invalid verifier token id");
            if (std::find(eos.begin(), eos.end(), token) != eos.end()) {
                hit_eos = true;
                break;
            }
        }
        // The shipped serial adapter uses ModelSession's keep contract. For
        // the stock lazy-settle models the next position is the revoke boundary;
        // it never advances across a rejected proposal.
        const auto kept = commit(keep);
        if (!kept.ok()) return bad(End::Keep, kept.status, "decode_kept", kept.message);
        ++r.windows;
        r.rows += req.n_tokens;
        r.offered += n;
        r.accepted += accepted;
        r.pos += keep;
        anchor = picks[keep - 1];
        for (int i = 0; i < keep; ++i) {
            if (stopped() || !emit(picks[i])) { r.end = End::Cancelled; return r; }
            ++r.emitted;
        }
        if (hit_eos) { r.end = End::Eos; return r; }
    }
    return r;
}

}  // namespace basalt::bridge::generic_draft
