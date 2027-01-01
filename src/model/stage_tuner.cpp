// src/model/stage_tuner.cpp - see include/basalt/model/stage_tuner.hpp.
#include "basalt/model/stage_tuner.hpp"

#include <algorithm>
#include <cmath>
#include <array>
#include <cstdint>
#include "sol_host_plan.hpp"

namespace basalt::model {

namespace {
constexpr int kMinChunks = 4;        // fewer chunks are mostly fill and drain
constexpr double kMinGain = 0.03;    // a move needs the pipeline this much shorter
constexpr double kMinLinkPeerLayers = 2.0;   // a link-capped peer needs at least this many layers to pay for pipeline overhead
}  // namespace

namespace {
double stage_read_stock(int end, int n1, double a, double b, int chunks) {
    const double n0 = (double) ((int64_t) end - n1);
    double done = 0;
    for (int64_t j = 1; j <= chunks; ++j) done = std::max((double) j * n0 * a, done) + (double) n1 * b;
    return done + (double) n1 * a;
}
}

double StageTuner::read_ms(int n1, double a, double b, int chunks) const {
#ifdef BLOOD_SOL_HOST_PLAN
    if (sol_plan::enabled() && n1 >= 0 && n1 <= end_ && chunks >= 0) {
        const std::array<uint64_t, 6> in{sol_plan::Read, (uint64_t) end_, (uint64_t) n1, (uint64_t) chunks,
                                         sol_plan::bits(a), sol_plan::bits(b)};
        std::array<uint64_t, 1> out{};
        if (sol_plan::run(in, out) == sol_plan::Status::Ok && std::isfinite(sol_plan::number(out[0]))) {
            sol_plan::consumed(sol_plan::Read);
            return sol_plan::number(out[0]);
        }
    }
#endif
    return stage_read_stock(end_, n1, a, b, chunks);
}

bool StageTuner::observe(int cut, int chunks, double total_ms, double stage_ms) {
    if (!active_ || chunks < kMinChunks || cut < 1 || cut >= end_ ||
        widest_ < 0 || widest_ > end_ || cut_ < widest_ || cut_ > end_ ||
        !std::isfinite(total_ms) || !std::isfinite(stage_ms) || total_ms <= 0 || stage_ms <= 0) return false;
    const int n1 = end_ - cut;
#ifdef BLOOD_SOL_HOST_PLAN
    if (sol_plan::enabled()) {
        const std::array<uint64_t, 8> in{sol_plan::Observe, (uint64_t) end_, (uint64_t) widest_, (uint64_t) cut_,
                                         (uint64_t) cut, (uint64_t) chunks, sol_plan::bits(total_ms), sol_plan::bits(stage_ms)};
        std::array<uint64_t, 1> out{};
        if (sol_plan::run(in, out) == sol_plan::Status::Ok &&
            out[0] >= (uint64_t) widest_ && out[0] <= (uint64_t) end_) {
            const bool moved = (int) out[0] != cut_;
            cut_ = (int) out[0];
            sol_plan::consumed(sol_plan::Observe);
            return moved;
        }
    }
#endif
    // the stage's cost per layer and chunk is what it did; the main card's is the one that makes the pipeline take
    // as long as the read did (the read is longer for a larger cost, so the cost is found by bisection)
    const double b = stage_ms / ((double) chunks * (double) n1);
    double lo = 0, hi = total_ms / (double) cut;
    for (int i = 0; i < 48; ++i) {
        const double mid = 0.5 * (lo + hi);
        (stage_read_stock(end_, n1, mid, b, chunks) < total_ms ? lo : hi) = mid;
    }
    const double a = 0.5 * (lo + hi);
    int best = end_ - cut_;
    double best_ms = stage_read_stock(end_, best, a, b, chunks);
    const double keep_ms = best_ms;
    for (int64_t n = 0; n <= (int64_t) end_ - widest_; ++n) {
        const double ms = stage_read_stock(end_, (int) n, a, b, chunks);
        if (ms < best_ms) {
            best_ms = ms;
            best = (int) n;
        }
    }
    if (best == end_ - cut_ || !(best_ms < (1.0 - kMinGain) * keep_ms)) return false;
    cut_ = end_ - best;
    return true;
}

std::vector<int> link_stage_cuts(const std::vector<int>& bw_first, const std::vector<double>& bw_shares,
                                 const std::vector<double>& link_gbps, int n_layers, int lo) {
    const size_t n = bw_first.size();
    const int min_main = std::max(lo, 1);
    if (n < 2 || bw_shares.size() != n || link_gbps.size() != n || n_layers <= min_main) return bw_first;
    if (bw_shares[0] <= 0.0 || link_gbps[0] <= 0.0) return bw_first;
    for (size_t i = 0; i < n; ++i)
        if (bw_first[i] < 0 || bw_first[i] > n_layers || !std::isfinite(bw_shares[i]) ||
            bw_shares[i] < 0.0 || !std::isfinite(link_gbps[i]) || link_gbps[i] <= 0.0) return bw_first;
#ifdef BLOOD_SOL_HOST_PLAN
    if (sol_plan::enabled() && n <= 64) {
        std::array<uint64_t, 4 + 3 * 64> in{sol_plan::Links, n, (uint64_t) n_layers, (uint64_t) min_main};
        std::array<uint64_t, 64> out{};
        for (size_t i = 0; i < n; ++i) {
            in[4 + i * 3] = (uint64_t) bw_first[i];
            in[5 + i * 3] = sol_plan::bits(bw_shares[i]);
            in[6 + i * 3] = sol_plan::bits(link_gbps[i]);
        }
        if (sol_plan::run({in.data(), 4 + 3 * n}, {out.data(), n}) == sol_plan::Status::Ok &&
            std::all_of(out.begin(), out.begin() + n, [=](uint64_t x) { return x <= (uint64_t) n_layers; })) {
            // A no-cap result is the original cut, including its original ordering.
            std::vector<int> first;
            first.reserve(n);
            for (size_t i = 0; i < n; ++i) first.push_back((int) out[i]);
            sol_plan::consumed(sol_plan::Links);
            return first;
        }
    }
#endif

    std::vector<double> w(n, 0.0);
    std::vector<bool> link_capped(n, false);
    w[0] = 1.0;
    bool any_capped = false;
    for (size_t i = 1; i < n; ++i) {
        if (link_gbps[i] <= 0.0) return bw_first;
        const double r_bw = bw_shares[i] / bw_shares[0];
        const double r_link = link_gbps[i] / link_gbps[0];
        if (!std::isfinite(r_bw) || !std::isfinite(r_link)) return bw_first;
        if (r_link < r_bw) {
            w[i] = r_link;
            link_capped[i] = true;
            any_capped = true;
        } else {
            w[i] = r_bw;
        }
    }
    if (!any_capped) return bw_first;

    for (;;) {
        double sum = 0.0;
        for (double x : w) sum += x;
        if (!std::isfinite(sum) || sum <= 0.0) return bw_first;
        bool dropped = false;
        for (size_t i = 1; i < n; ++i) {
            if (w[i] > 0.0 && link_capped[i] && (w[i] / sum) * (double) n_layers < kMinLinkPeerLayers) {
                w[i] = 0.0;
                dropped = true;
            }
        }
        if (!dropped) break;
    }

    double sum = 0.0;
    for (double x : w) sum += x;
    const int max_peer_layers = n_layers - min_main;
    std::vector<int> peer_layers(n, 0);
    int64_t total_peer = 0;
    for (size_t i = 1; i < n; ++i) {
        if (w[i] <= 0.0) continue;
        const int bw_end = i + 1 < n ? bw_first[i + 1] : n_layers;
        const int bw_cnt = std::max(0, bw_end - bw_first[i]);
        const int want = std::max(1, (int) std::lround((w[i] / sum) * (double) n_layers));
        peer_layers[i] = link_capped[i] ? std::min(bw_cnt, want) : want;
        total_peer += peer_layers[i];
    }
    while (total_peer > max_peer_layers) {
        size_t best = 0;
        for (size_t i = 1; i < n; ++i)
            if (peer_layers[i] > peer_layers[best]) best = i;
        if (best == 0 || peer_layers[best] <= 0) break;
        --peer_layers[best];
        --total_peer;
    }

    std::vector<int> first(n, 0);
    int at = n_layers;
    for (size_t i = n; i-- > 1;) {
        at -= peer_layers[i];
        first[i] = at;
    }
    return first;
}

}  // namespace basalt::model
