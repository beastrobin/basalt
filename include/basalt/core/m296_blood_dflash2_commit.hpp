// include/basalt/core/m296_blood_dflash2_commit.hpp - the M296 DFlash2 block drafter's commit host
// planning Blood bridge. The pure Blood m296_dflash2_commit export (blood_m193.dll) plans the commit's
// host decisions (validation / split / staging-ring wrap / from_ floor / kv-layer chunking / multi-window
// commit validation) from the current state; the stock decode/dflash2_commit.cpp keeps the CUDA copies /
// gemm / norm / rope / attn_qk_prepare / stream sync and the ring buffers.
//
// Opt-in: BLOOD_M296_DFLASH2_COMMIT=1. Default off keeps the stock C++ commit. A missing DLL or a Blood
// error leaves ok = false so the consumer keeps the stock decision (safe fallback). Success-only count.
#pragma once

#include <cstdint>
#include <vector>

namespace basalt::core::m296 {

// mode 0: the commit_plan. error: 0 none, 1 a commit outside the drafter's rows, 2 a session without its
// rings. split: lane 1's scratch smaller than the commit -> step = scratch_rows, n_sub recursive
// sub-commits. ring_at_next: the staging ring's next `at` (n when it wraps). from_next: min(from_cur, pos).
struct CommitPlanM {
    bool ok = false;
    uint64_t error = 0;
    uint64_t split = 0;
    uint64_t step = 0;
    uint64_t n_sub = 0;
    uint64_t ring_at_next = 0;
    uint64_t from_next = 0;
};

// mode 1: the kv_layers. per = max(1, min({layers, kTapRows / t, kv_rows / t})), t = max(T, 1); the
// kv_project loop's chunk count = ceil(layers / per).
struct KvLayersM {
    bool ok = false;
    uint64_t per = 0;
    uint64_t n_chunks = 0;
    uint64_t has_layers = 0;
};

// mode 2: the commit_window. error: 0 none, 1 outside the drafter's rows, 2 not at row 0 / exceed the
// segments, 3 not in row order. T = max(row0 + n).
struct CommitWindowM {
    bool ok = false;
    uint64_t error = 0;
    uint64_t T = 0;
};

bool blood_dflash2_commit_enabled();
uint64_t call_count();
bool m296_run_raw(std::vector<uint8_t>& in,std::vector<uint8_t>& out);

CommitPlanM blood_commit_plan(int lane, int sess, int row0, int n, int64_t pos, int lane_rows,
                              bool has_rings, int scratch_rows, int lanes_count, int64_t at, int kstages,
                              int64_t from_cur, int64_t srows);
KvLayersM blood_kv_layers(int64_t layers, int64_t ktap_rows, int64_t kv_rows, int64_t T);
CommitWindowM blood_commit_window(int count, int rings_count, int ksegs_max, int lane_rows_0, int row0_0,
                                  const int* row0, const int* n);

}  // namespace basalt::core::m296