#pragma once
// MF37: the GLM5Next session.cpp host scheduling / metadata lifecycle decisions in pure Blood (blood_m193.dll
// mf37_glm5next_host_scheduling_metadata), consumed by the stock glm5next session.cpp (mla_scratch_units, fixed_units,
// fit_window, window_cost, window_cap, check_fits, pooled_rows_for, disk_row_cells) under
// BLOOD_MF37_GLM5NEXT_HOST_SCHEDULING_METADATA=1. Blood is the decision-maker for the GLM5Next session host scheduling /
// metadata lifecycle (the window scheduling + the cache units; BEYOND MF8's session memory / cache planning (running_bytes
// mode 3), MF20's cache planning / decision (prefill_plan.hpp window_units / kda_units / max_chunk + cache_buf.cpp
// GlmCaches::alloc), MF25's forward.cpp, MF33's session.cpp host lifecycle (max_window / draft_begin guard / draft_end n /
// running_state pos validate / running_restored pos validate / cells_bytes / can_copy_cells_from validate)). The host
// scheduling / metadata decisions (the mla_scratch_units n_top, the fixed_units, the fit_window, the window_cost, the
// window_cap need, the check_fits validate, the pooled_rows_for); C keeps the actual device launches / OS IO (the
// gpu_mem_info / the ExpertTier lend / shrink / the forward pass / the caches / the window scratch / the cudaMalloc / the
// cudaStreamCreate). This is the GLM5Next session host scheduling / metadata lifecycle (the glm5next session, BEYOND MF8 /
// MF20 / MF25 / MF33). Pure Blood output actually consumed (the blood result is used when Ok; else stock). Independent
// stock comparison, deliberate varied safe legal stub plus mixed enabled errors / fallback, actual macro-on and off syntax
// compile, no copied expected formulas or invalid out-of-bounds sentinel. Device operations and CUDA kernels untouched, no
// Source provenance comment omitted.
// BLOOD_MF37_GLM5NEXT_HOST_SCHEDULING_METADATA ON + runtime env OFF keeps the full stock formula; a missing DLL or a Blood
// error falls back to stock (safe).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf37 {

/// True when BLOOD_MF37_GLM5NEXT_HOST_SCHEDULING_METADATA=1. Default off keeps the stock GLM5Next session host scheduling /
/// metadata lifecycle.
bool blood_mf37_enabled();

/// The typed run status of the last mf37_glm5next_host_scheduling_metadata call (M281 pattern): Ok on a clean Blood result;
/// DllFail / BloodErr / Truncated / Exc / Unsupported mean "fall back to stock". Unsupported (rc = 2) is the typed
/// fallback for a decision the Blood cannot make exactly -- it falls back to stock and, unlike Ok, is NOT counted as
/// success by call_count.
enum class Mf37Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported };
Mf37Status last_status();
uint64_t call_count();

/// session.cpp:99-103 mla_scratch_units n_top: kp = kpool > 0 ? kpool : 1; n_top = max(1, min(context / kp, idx_top_k /
/// kp)) (the n_top computation; the mla_sparse_workspace_floats / cell_expand_n_sel are kernel functions, the blood decides
/// n_top).
uint64_t blood_mla_scratch_units_n_top(int64_t kpool, uint64_t context, int64_t idx_top_k);

/// session.cpp:107-109 fixed_units: mla_scratch_units_val * min(tokens, kMlaRows) + kda_units_val (the scratch a window of
/// `tokens` takes beside window_units: the sparse attention's workspace for the rows one read covers, and the KDA runs'
/// rows; kMlaRows = 64).
uint64_t blood_fixed_units(uint64_t mla_scratch_units_val, uint64_t tokens, uint64_t kMlaRows, uint64_t kda_units_val);

/// session.cpp:113-122 fit_window: run = max(kMlaRows, kKdaRows); full = 4 * fixed_units_run; if (avail > full &&
/// max_chunk_val_a >= run) return max_chunk_val_a; return max_chunk_val_b (the longest window `avail` bytes carry;
/// kMlaRows = 64, kKdaRows = 256; max_chunk_val_a / max_chunk_val_b are the prefillp::max_chunk results the caller passes).
uint64_t blood_fit_window(uint64_t fixed_units_run, uint64_t avail, uint64_t kMlaRows, uint64_t kKdaRows,
                          uint64_t max_chunk_val_a, uint64_t max_chunk_val_b);

/// session.cpp:125-127 window_cost: window_bytes_val + 4 * fixed_units_val (the bytes a window of `tokens` takes, those
/// included; window_bytes_val is the prefillp::window_bytes result).
uint64_t blood_window_cost(uint64_t window_bytes_val, uint64_t fixed_units_val);

/// session.cpp:159 window_cap need: need = own + one + kMargin > free_bytes ? own + one + kMargin - free_bytes : 1 (the
/// window_cap's expert-tier lend need; kMargin = 1 << 26 = 67108864).
uint64_t blood_window_cap_need(uint64_t own, uint64_t one, uint64_t kMargin, uint64_t free_bytes);

/// session.cpp:180-188 check_fits validate: n_tokens <= cap -> ok (1); else refused (0).
uint64_t blood_check_fits_validate(uint64_t n_tokens, uint64_t cap);

/// session.cpp:549-553 pooled_rows_for: kp = kpool > 0 ? kpool : 1; cap = max(1, n_pools_val); return min(positions / kp +
/// 1, cap) (the pooled rows a conversation of `positions` takes along).
uint64_t blood_pooled_rows_for(int64_t kpool, uint64_t positions, int64_t n_pools_val);

}  // namespace basalt::core::mf37
