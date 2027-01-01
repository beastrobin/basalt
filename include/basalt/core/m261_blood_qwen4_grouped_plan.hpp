#pragma once
// M261: the Qwen4exp (production Qwen4) prefill grouped-plan + Alloc host decisions in pure Blood
// (blood_m193.dll m261_qwen4_grouped_plan), consumed by the stock prefill::detail (grouped_plan.hpp a
// host-only planning header + layout.hpp's Alloc bump / count_only rules) under
// BLOOD_M261_QWEN4_GROUPED_PLAN=1. Blood is the decision-maker for the layer-group partitioning, the
// super-chunk windows, the layer-grouped vs chunk-major decision and the Alloc size / bump-offset
// rules; C keeps the actual CUDA handles, the device memory and the cudaMalloc path.
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::m261 {

/// True when BLOOD_M261_QWEN4_GROUPED_PLAN=1. Default off keeps the stock grouped-plan policy.
bool blood_qwen4_grouped_plan_enabled();

/// The flat mirror of prefill::detail::LayerGroup.
struct LayerGroupM {
    int64_t lb = 0, le = 0, qsa_begin = 0, qsa_end = 0;
};
/// The flat mirror of prefill::detail::SuperWindow.
struct SuperWindowM {
    uint64_t chunk_begin = 0, chunk_end = 0;
    int64_t tok_begin = 0, tok_count = 0;
};
/// The flat mirror of prefill::detail::GroupedPlanInput.
struct GroupedPlanInputM {
    std::vector<int64_t> chunk_lens;
    int64_t pos0 = 0, n_groups = 0, n_qsa_groups = 0;
    uint64_t rb_row_bytes = 0, tap_bytes_per_chunk = 0, kv_block_bytes = 0;
    int64_t page_size = 4;
    bool disk_kv = false;
    double link_gbps = 0.0, card_bw_gbps = 0.0;
    int64_t qsa_interval = 4;
    uint64_t host_budget_bytes = 0;
};
/// The flat mirror of prefill::detail::GroupedPlan.
struct GroupedPlanM {
    bool use_grouped = false;
    std::vector<SuperWindowM> windows;
    int64_t max_win_tokens = 0;
    uint64_t max_win_chunks = 0;
    double est_kv_saved_ms = 0.0, est_rb_ms = 0.0;
};
/// The flat mirror of the Alloc size / count_only / bump-offset host rules.
struct AllocM {
    uint64_t bytes = 0, used_after = 0, p_off = 0;
    bool ok = true;
};

/// build_layer_groups: partitions [lb, le) into contiguous groups of up to qsa_per_group QSA layers.
std::vector<LayerGroupM> blood_build_layer_groups(int64_t lb, int64_t le, int64_t qsa_interval,
                                                  int64_t qsa_per_group = 1);
/// tap_write_layer: the global layer a drafter tap slot writes into.
int64_t blood_tap_write_layer(int64_t target_layer, int64_t n_layers, bool hc_mean);
/// grouped_host_budget_bytes: the safe pageable host RAM budget.
uint64_t blood_grouped_host_budget_bytes(uint64_t avail_mib);
/// partition_super_windows: partitions chunk_lens into super-chunk windows fitting the budget.
std::vector<SuperWindowM> blood_partition_super_windows(const std::vector<int64_t>& chunk_lens,
                                                        uint64_t rb_row_bytes, uint64_t tap_bytes_per_chunk,
                                                        uint64_t budget_bytes);
/// plan_layer_grouped: the main decision (layer-grouped vs chunk-major prefill).
GroupedPlanM blood_plan_layer_grouped(const GroupedPlanInputM& in);
/// alloc_take: the Alloc size / count_only / bump-offset host rules.
AllocM blood_alloc_take(uint64_t n, uint64_t sizeof_t, bool count_only, bool has_base, uint64_t used,
                        uint64_t cap);

/// How many times the Blood Qwen4 grouped-plan policy ran.
uint64_t call_count();

}  // namespace basalt::core::m261