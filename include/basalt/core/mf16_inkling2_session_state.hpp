#pragma once
// MF16: the Inkling-2-Mini actual session state / checkpoint / KV restore in pure Blood
// (blood_m193.dll mf16_inkling2_session_state), consumed by the stock inkling2 session_state.cpp (caches_usable /
// count_backed / drop_stale_read_ahead / ensure_positions / running_state / cells_bytes) under
// BLOOD_MF16_INKLING2_SESSION_STATE=1. Blood is the decision-maker for the Inkling-2 session's state / checkpoint /
// KV restore -- the caches usable (the drafter's usable + every pooled KV usable), the positions every full-attention
// cache backs (the context, the mapped granules' cells, the drafter's backed cells), the decode read-ahead's dropped
// records (the visits * 4 bytes), the KV pool's target positions (the grow granule), the running state's checkpoint
// (the rings' moved-on / the session's position / the valid cells) and the cached cells (the full visits' k + v * 2 *
// positions * cell_bytes + the drafter's); C keeps the GPU kernel / launch and the OS IO. This is the Inkling-2
// actual session state / checkpoint / KV restore (the inkling2 session, BEYOND MF10's session / layer-split / cache
// planning -- memory_plan.cpp layer_dense_bytes / split_visit_kv / visit_cells / expert_layer_bytes /
// experts_total_bytes / host.pinned bytes); MF10 did the Inkling-2 session / layer-split / cache planning, this is
// the Inkling-2 session's own state / checkpoint / KV restore. The Inkling-2 weights are SHA-verified
// Source provenance comment omitted.
// are geometry-driven. Compile macro BLOOD_MF16_INKLING2_SESSION_STATE ON + runtime env OFF keeps the full stock
// formula; a missing DLL or a Blood error falls back to stock (safe).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf16 {

/// True when BLOOD_MF16_INKLING2_SESSION_STATE=1. Default off keeps the stock inkling2 session state / checkpoint / KV restore.
bool blood_mf16_enabled();

/// The typed run status of the last mf16_inkling2_session_state call (M281 pattern): Ok on a clean Blood result;
/// DllFail / BloodErr / Truncated / Exc / Unsupported mean "fall back to stock". Unsupported (rc = 2) is the
/// typed fallback for a decision the Blood cannot make exactly -- it falls back to stock and, unlike Ok, is NOT
/// counted as success by call_count.
enum class Mf16Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported };
Mf16Status last_status();
uint64_t call_count();

/// caches_usable (session_state.cpp:7-15): ok = dspark_usable && every pooled KV usable (bit i of pooled_usable =
/// pooled[i].usable()).
bool blood_caches_usable(bool dspark_usable, uint64_t n_pooled, uint64_t pooled_usable);

/// count_backed (session_state.cpp:18-23): backed = context; for each PooledKv p, if !p.empty() backed = min(backed,
/// cell_backing / position_bytes); if dspark_on backed = min(backed, max(0, dspark_backed_cells - kDsBlock)). The
/// harness passes a single cell_backing/position_bytes (the minimum over the pooled caches).
int64_t blood_count_backed(int64_t context, uint64_t n_pooled, uint64_t cell_backing, uint64_t position_bytes,
                           bool dspark_on, int64_t dspark_backed_cells, int64_t kDsBlock);

/// drop_stale_read_ahead (session_state.cpp:28-37): memset_bytes = visits * 4 (the read-ahead records dropped).
uint64_t blood_drop_stale_read_ahead(uint64_t visits);

/// ensure_positions_target (session_state.cpp:44-149): positions <= backed -> ok, target = positions; else target =
/// min(context, (positions + kv_step - 1) / kv_step * kv_step).
struct EnsurePositionsCheck { bool ok; int64_t target; };
EnsurePositionsCheck blood_ensure_positions_target(int64_t positions, int64_t backed, int64_t context, int64_t kv_step);

/// running_state_validate (session_state.cpp:297-329): pos < 0 || pos > context || (save && pos > cells_valid) ->
/// error_code 1 "inkling2: checkpoint past valid cells"; save && stale -> error_code 2 stale; save && hist_size - pos
/// > kWindowRows -> error_code 3 "inkling2: the rings have moved on more than N positions past the checkpoint"; save
/// && pos > hist_size -> error_code 4 "inkling2: a checkpoint past the session's position".
struct RunningStateCheck { bool ok; int error_code; int error_kind; };
RunningStateCheck blood_running_state_validate(int64_t pos, int64_t context, int64_t cells_valid, bool save,
                                               bool stale, int64_t hist_size, int64_t kWindowRows);

/// cells_bytes (session_state.cpp:399-404): cells_bytes = n_full_visits * 2 * positions * cell_bytes +
/// dspark_cells_bytes (the full visits' k + v).
uint64_t blood_cells_bytes(int64_t positions, uint64_t n_full_visits, uint64_t cell_bytes,
                           uint64_t dspark_cells_bytes);

}  // namespace basalt::core::mf16
