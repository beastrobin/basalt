#pragma once
// M283: the Qwen4exp PLE/engram stripe host planning in pure Blood (blood_m193.dll m283_ple_stripe),
// consumed by the stock prefill/ple.cpp (ple_gather / ple_land / ple_rows) under
// BLOOD_M283_PLE_STRIPE=1. Blood plans the host decisions from the explicit current state; C keeps the
// CUDA events / memcpy / async launches, the tp2 rank handshake, the ngram_rows hashing, the PleReader
// gather_rows / warm_rows IO and the GEMM / post-op kernels.
#include <cstdint>

namespace basalt::core::m283 {

/// True when BLOOD_M283_PLE_STRIPE=1. Default off keeps the stock C++ planning.
bool blood_ple_stripe_enabled();

/// mode 0: the split-gather decision + the part boundaries (part w covers [bound[w], bound[w+1])).
struct GatherPlanM {
    bool ok = false;
    uint64_t nt = 1;
    uint64_t split = 0;
    uint64_t bound[9] = {0};
};
GatherPlanM blood_gather_plan(uint64_t T, bool is_mmap, bool locked, bool ram_staged, uint64_t k_per_thread);

/// mode 1: the ple_land state transition. state: 0 ok, -1 the gather future failed (explicit rejection).
struct LandPlanM {
    bool ok = false;
    int64_t state = 0;
    uint64_t side = 0, next_gather = 0, gather_buf = 0, buf_new = 0, warm_restart = 0, warm_slices = 0;
    uint64_t slice_a[64] = {0}, slice_b[64] = {0};
};
LandPlanM blood_land_plan(bool ple_pending, bool ple_next_ok, bool side_in, bool ple_go_null,
                          bool ple_pageable_empty, uint64_t c0, uint64_t T, uint64_t n, uint64_t buf,
                          bool warm_pending, bool warm_pos0_eq, uint64_t warm_tok_len, uint64_t k_slice);

/// mode 2: the batched PLE rows' sub-batch carve plan.
struct RowsPlanM {
    bool ok = false;
    uint64_t per_token = 0, SB = 0, subs = 0;
    uint64_t sub_start[64] = {0}, sub_nb[64] = {0};
};
RowsPlanM blood_rows_plan(uint64_t T, uint64_t region_bytes, uint64_t HD, uint64_t N);

/// How many times the Blood PLE stripe planning ran successfully (success-only count).
uint64_t call_count();

}  // namespace basalt::core::m283