#pragma once
// M253: the deepseek41 text-model prefill chunk sizing + memory scheduling in pure Blood
// (blood_m193.dll m253_prefill_plan), consumed by the stock prefillp (prefill_plan.hpp, free of CUDA)
// under BLOOD_M253_PREFILL_PLAN=1. Blood is the decision-maker for how big a prompt chunk the free
// device memory can carry, when the compressed caches give memory back, and the Engram / staging
// sizing; C keeps the irreplaceable device memory, the CUDA streams and the model state (the refusal
// string stays stock).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::m253 {

/// True when BLOOD_M253_PREFILL_PLAN=1. Default off keeps the stock prefillp policy.
bool blood_prefill_plan_enabled();

/// The model sizes the prompt workspaces depend on (the flat mirror of prefillp::Dims).
struct PrefillDims {
    int64_t n_embd = 0, n_used = 0, n_expert = 0, n_ff_exp = 0;
    int64_t hc_coef = 24, hc_splits = 8, engram_cols = 0;
    uint64_t expert_blob_bytes = 0, engram_row_bytes = 0;
    uint64_t attn_fixed_bytes = 0, attn_token_bytes = 0, stq_dq_bytes = 0;
    bool native_experts = true;
};

/// plan_chunk: the largest chunk a prompt of `tokens` can use (halving from max_chunk, never below
/// min_chunk) that leaves `margin` free. error_code: 0 ok, 1 not enough free device memory.
uint64_t blood_plan_chunk(const PrefillDims& d, uint64_t free_bytes, uint64_t margin, int tokens, int max_chunk,
                          int min_chunk, int& chunk_out, int& error_code);
/// per_token_bytes / fixed_bytes / workspace_bytes / ahead_bytes / chunk_bytes.
uint64_t blood_per_token_bytes(const PrefillDims& d);
uint64_t blood_fixed_bytes(const PrefillDims& d, int chunk);
uint64_t blood_workspace_bytes(const PrefillDims& d, int chunk);
uint64_t blood_ahead_bytes(const PrefillDims& d);
uint64_t blood_chunk_bytes(const PrefillDims& d, int chunk, int tokens);
/// stage_rows: (token, slot) rows one expert launch of a chunk handles.
int64_t blood_stage_rows(int64_t n_used, int chunk, int64_t experts);
/// engram_stripe / engram_scratch_rows.
int blood_engram_stripe(int cap);
int blood_engram_scratch(int cap);
/// keep_positions: the positions the caches keep when a new sequence starts.
int64_t blood_keep_positions(int64_t backed, const std::vector<int>& ratios, int fmt);

// M255: the deepseek41 prefill peer / CPU split (the residual prefillp functions).

/// The flat mirror of prefillp::StqPeerItem.
struct StqPeerItemM {
    int64_t rows = 0;
    uint64_t bytes = 0;
    bool from_ram = true;
};
/// The flat mirror of prefillp::StqPeerSplit.
struct StqPeerSplitM {
    bool peer_f16_ok = false;
    size_t pull_from_peer = 0;
    size_t give_from_ram = 0;
};
/// The flat mirror of prefillp::StqPeerDims.
struct StqPeerDimsM {
    int64_t n_embd = 0, n_ff = 0, max_tokens = 0, max_rows = 0;
    uint64_t max_blob_bytes = 0, fused_scratch_bytes = 0, fused_plan_bytes = 0;
};
/// The flat mirror of prefillp::StqPeerConfig.
struct StqPeerConfigM {
    int64_t chunk_rows = 0;
    bool with_acc = false;
    bool fp16_x = false;
};
/// The flat mirror of prefillp::CpuExpertRows.
struct CpuExpertRowsM {
    int64_t pairs = 0;
    int new_inputs = 0;
};
/// The flat mirror of prefillp::CpuPrefillRates.
struct CpuPrefillRatesM {
    double link0 = 0.0, rows0 = 0.0, batch_base_s = 0.0, batch_row_s = 0.0, quant_tok_s = 0.0;
    int max_t = 8;
};

/// plan_stq_peer_split: the main-vs-peer split of one STQ/EXL3 prefill layer from measured rates.
StqPeerSplitM blood_plan_stq_peer_split(double link0, double rows0, double link1, double rows1, int n_tokens,
                                        int n_embd, int fused_rows, bool peer_f16_ok, double main_work,
                                        double main_bytes, const std::vector<StqPeerItemM>& peer_items,
                                        const std::vector<StqPeerItemM>& ram_items, bool peer_reduce);
/// cpu_prefill_take: how many pinned RAM experts the CPU computes beside the main GPU.
int blood_cpu_prefill_take(const CpuPrefillRatesM& r, const std::vector<CpuExpertRowsM>& ram_rows,
                           int64_t main_rows, double main_bytes, double blob, double x_row_bytes,
                           double out_row_bytes, int max_cpu_rows, bool keep_one_gpu = false, int small_rows = 0);
/// stq_peer_footprint / stq_peer_pick_config / stq_peer_reserve_bytes.
uint64_t blood_stq_peer_footprint(const StqPeerDimsM& d, int64_t chunk_rows, bool with_acc = false,
                                  bool fp16_x = false);
StqPeerConfigM blood_stq_peer_pick_config(const StqPeerDimsM& d, uint64_t avail, bool enable_reduce,
                                          bool allow_fp16_x);
uint64_t blood_stq_peer_reserve_bytes(const StqPeerDimsM& d);

// M256: the deepseek41 prefill file / read-state planning (the residual prefillp helpers).

/// The flat mirror of prefillp::FileSpan.
struct FileSpanM {
    uint64_t offset = 0, bytes = 0, skip = 0;
};
/// The flat mirror of prefillp::FileStage.
struct FileStageM {
    size_t stride = 0, places = 0;
};

/// file_span / file_stride / file_stage / file_pieces: the file read planning.
FileSpanM blood_file_span(uint64_t section, uint64_t length, uint64_t offset, uint64_t bytes, uint64_t align);
uint64_t blood_file_stride(uint64_t largest, uint64_t align);
FileStageM blood_file_stage(size_t pieces, size_t slot, size_t align);
int blood_file_pieces(uint64_t slot, uint64_t align);
/// far_below / whole_from / may_save / may_decode / may_resume: the read-state lifecycle.
int64_t blood_far_below(int64_t stop, int n_layers, int skip_layer, int window);
int64_t blood_whole_from(int64_t stop, int window);
bool blood_may_save(int64_t pos, int64_t whole);
bool blood_may_decode(int64_t pos, int64_t whole);
bool blood_may_resume(int64_t pos, int64_t held, int64_t stop, int64_t whole, int window);
/// short_prefill_reusable / attn_batch_cacheable.
bool blood_short_prefill_reusable(bool short_prompt, int cached_cap, int tokens);
bool blood_attn_batch_cacheable(int max_tokens);
/// stq_file_reader_allowed / iq_prefill_allowed / adaptive_cpu_allowed.
bool blood_stq_file_reader_allowed(int cards, bool peer, bool all_stq);
bool blood_iq_prefill_allowed(int cards, bool is_exl3, bool per_expert);
bool blood_adaptive_cpu_allowed(int cards, bool peer, bool has_stq, bool reproducible, int workers);
/// plan_chunk_tokens / engram_layer_order.
int blood_plan_chunk_tokens(int reopen_plan, int total_tokens, int n_tokens, bool more);
std::vector<size_t> blood_engram_layer_order(const std::vector<int>& layers, int n_run, bool picture_rows);
/// prime_iq_experts: the expert priming order (limit, recent order, startup fill). rank[r] is the
/// startup ranking; issue_mask[e] is whether expert e is issuable. Returns the primed experts in order.
std::vector<int> blood_prime_iq_experts(int rows, size_t places, const std::vector<int>& recent, int experts,
                                        const std::vector<int>& rank, const std::vector<uint8_t>& issue_mask);

/// How many times the Blood prefill plan ran.
uint64_t call_count();

}  // namespace basalt::core::m253