// src/model/batch_window.cpp - a batch window's segments and rows (batch_window.hpp).
#include "basalt/model/batch_window.hpp"
#include "sol_host_plan.hpp"

#include <array>
#include <limits>

namespace basalt::model {

namespace {
using Seg = BatchWindow::Seg;
using SegArray = std::array<Seg, kernels::kWindowSegsMax>;

// Metadata validation runs before touching any token pointer; integer overflow,
// narrowing to the device's int32 positions, and a rejected cap cannot trigger a
// huge copy or a wrapped address. Ordinary malformed windows keep the same error
// strings and (when it fits the cap) preceding valid segments.
struct BatchPlan {
    SegArray segs{};
    int count = 0, rows = 0;
    int64_t max_pos = 0;
    bool valid = false;
    bool materialize = true;
    std::string error;
};

BatchPlan stock_plan(const DecodeRequest* reqs, int n, int cap, int64_t context) {
    BatchPlan p;
    constexpr int max_i32 = std::numeric_limits<int32_t>::max();
    if (n < 1 || n > kernels::kWindowSegsMax) {
        p.error = "a batch of " + std::to_string(n) + " windows";
        return p;
    }
    if (!reqs) {
        p.error = "an empty window in a batch";
        return p;
    }
    for (int i = 0; i < n; ++i) {
        const DecodeRequest& r = reqs[i];
        if (r.n_tokens < 1 || r.tokens == nullptr) {
            p.error = "an empty window in a batch";
            break;
        }
        if (r.pos < 0 || r.pos > context || r.n_tokens > context - r.pos ||
            r.pos > max_i32 || (int64_t) r.n_tokens - 1 > max_i32 - r.pos) {
            p.error = "a window of the batch runs past the context";
            break;
        }
        if (r.n_tokens > max_i32 - p.rows) {
            const auto total = (int64_t) p.rows + r.n_tokens;
            p.error = "a batch of " + std::to_string(total) + " rows (at most " + std::to_string(cap) + ")";
            p.materialize = false;
            return p;
        }
        p.segs[p.count++] = {p.rows, r.n_tokens, r.pos};
        p.rows += r.n_tokens;
        p.max_pos = std::max<int64_t>(p.max_pos, r.pos + r.n_tokens - 1);
    }
    if (p.rows > cap) {
        if (p.error.empty())
            p.error = "a batch of " + std::to_string(p.rows) + " rows (at most " + std::to_string(cap) + ")";
        p.materialize = false;
        return p;
    }
    p.valid = p.error.empty();
    return p;
}

#ifdef BLOOD_SOL_HOST_PLAN
bool blood_plan(const DecodeRequest* reqs, int n, int cap, int64_t context, BatchPlan& p) {
    if (!sol_plan::enabled() || !reqs || n < 1 || n > kernels::kWindowSegsMax) return false;
    std::array<uint64_t, 4 + 3 * kernels::kWindowSegsMax> in{sol_plan::Batch, (uint64_t) n,
                                                             (uint64_t) cap, (uint64_t) context};
    for (int i = 0; i < n; ++i) {
        in[4 + 3 * i] = (uint64_t) reqs[i].n_tokens;
        in[5 + 3 * i] = (uint64_t) reqs[i].pos;
        in[6 + 3 * i] = reqs[i].tokens != nullptr;
    }
    std::array<uint64_t, 2 + kernels::kWindowSegsMax> out{};
    if (sol_plan::run({in.data(), (size_t) 4 + 3 * n}, {out.data(), (size_t) 2 + n}) != sol_plan::Status::Ok ||
        cap < 0 || out[0] > (uint64_t) cap || out[1] > (uint64_t) std::numeric_limits<int32_t>::max()) return false;
    uint64_t expected = 0, max_pos = 0;
    for (int i = 0; i < n; ++i) {
        const auto row = out[2 + i];
        const auto& r = reqs[i];
        if (!r.tokens || r.n_tokens <= 0 || row != expected || row > out[0] ||
            (uint64_t) r.n_tokens > out[0] - row || r.pos < 0 || r.pos > context ||
            r.n_tokens > context - r.pos || r.pos > std::numeric_limits<int32_t>::max() ||
            r.n_tokens - 1 > std::numeric_limits<int32_t>::max() - r.pos) return false;
        p.segs[i] = {(int) row, r.n_tokens, r.pos};
        expected += r.n_tokens;
        max_pos = std::max(max_pos, (uint64_t) (r.pos + r.n_tokens - 1));
    }
    if (expected != out[0] || max_pos != out[1]) return false;
    p.count = n; p.rows = (int) out[0]; p.max_pos = (int64_t) out[1]; p.valid = true;
    sol_plan::consumed(sol_plan::Batch);
    return true;
}
#endif
}

bool BatchWindow::build(const DecodeRequest* reqs, int n, int cap, int64_t context, std::string& err) {
    segs.clear();
    tokens.clear();
    positions.clear();
    rows = 0;
    max_pos = 0;
    BatchPlan p;
#ifdef BLOOD_SOL_HOST_PLAN
    if (!blood_plan(reqs, n, cap, context, p))
#endif
        p = stock_plan(reqs, n, cap, context);
    if (p.materialize) {
        segs.assign(p.segs.begin(), p.segs.begin() + p.count);
        for (int i = 0; i < p.count; ++i) {
            const auto& s = segs[(size_t) i];
            for (int t = 0; t < s.rows; ++t) {
                tokens.push_back(reqs[i].tokens[t]);
                positions.push_back((int32_t) (s.pos0 + t));
            }
        }
        rows = p.rows;
        max_pos = p.max_pos;
    }
    if (!p.valid) err = p.error;
    return p.valid;
}

kernels::WindowSegs BatchWindow::device_segs() const {
    kernels::WindowSegs s;
    if (segs.size() > (size_t) kernels::kWindowSegsMax || rows < 0) return s;
#ifdef BLOOD_SOL_HOST_PLAN
    if (sol_plan::enabled()) {
        const size_t n = segs.size();
        std::array<uint64_t, 3 + kernels::kWindowSegsMax> in{sol_plan::Device, n, (uint64_t) rows};
        for (size_t i = 0; i < n; ++i) in[3 + i] = (uint64_t) segs[i].row0;
        std::array<uint64_t, 2 + kernels::kWindowSegsMax> out{};
        if (sol_plan::run({in.data(), 3 + n}, {out.data(), 2 + n}) == sol_plan::Status::Ok &&
            out[0] == n && out[1 + n] == (uint64_t) rows &&
            std::equal(out.begin() + 1, out.begin()+1+n, in.begin() + 3)) {
            s.n = (int32_t) out[0];
            for (size_t i = 0; i <= n; ++i) s.row0[i] = (int32_t) out[1 + i];
            sol_plan::consumed(sol_plan::Device);
            return s;
        }
    }
#endif
    s.n = (int32_t) segs.size();
    for (size_t i = 0; i < segs.size(); ++i) s.row0[i] = segs[i].row0;
    s.row0[segs.size()] = rows;
    return s;
}

}  // namespace basalt::model
