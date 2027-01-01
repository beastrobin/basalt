#pragma once
// MF15: the ERNIE-5.5-Flash actual session state / continuation / checkpoint / KV restore in pure Blood
// (blood_m193.dll mf15_ernie55_session_state), consumed by the stock ernie55 session_state.cpp (running_bytes /
// running_restored / cells_bytes / can_copy_cells_from / save_cells / trim_kv) under BLOOD_MF15_ERNIE55_SESSION_STATE=1.
// Blood is the decision-maker for the ERNIE-5.5 session's state / continuation / checkpoint / KV restore -- the
// running bytes (the HCA layers' window + 2 * state bytes), the running restore (the checkpoint must not exceed valid
// cells, else the cells are dropped), the cached cells bytes (the DSA layers' positions * (dsa_row + idx_row) + the
// HCA layers' (positions / ratio + 1) * hca_row), the positional cache copy check (the two sessions of the same
// model, same nc / split / cut / hca / dsa sizes, positions within context / cells_valid / backed), the save cells
// sizing (the DSA k / v + the HCA pooled rows) and the elastic KV trim (the target, the freed positions); C keeps
// the GPU kernel / launch and the OS IO. This is the ERNIE-5.5 actual session state / continuation / checkpoint / KV
// restore (the ernie55 session, BEYOND MF9's cache / context planning -- context_policy.hpp dsa_bytes_per_position /
// bytes_per_position / dsa_base_positions / startup_positions / startup_kv_bytes / plan_context); MF9 did the ERNIE-
// 5.5 cache / context planning, this is the ERNIE-5.5 session's own state / continuation / checkpoint / KV restore.
// Source provenance comment omitted.
// metadata (not loaded), the formulas are geometry-driven. Compile macro BLOOD_MF15_ERNIE55_SESSION_STATE ON +
// runtime env OFF keeps the full stock formula; a missing DLL or a Blood error falls back to stock (safe).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf15 {

/// True when BLOOD_MF15_ERNIE55_SESSION_STATE=1. Default off keeps the stock ernie55 session state / continuation / checkpoint / KV restore.
bool blood_mf15_enabled();

/// The typed run status of the last mf15_ernie55_session_state call (M281 pattern): Ok on a clean Blood result;
/// DllFail / BloodErr / Truncated / Exc / Unsupported mean "fall back to stock". Unsupported (rc = 2) is the
/// typed fallback for a decision the Blood cannot make exactly -- it falls back to stock and, unlike Ok, is NOT
/// counted as success by call_count.
enum class Mf15Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported };
Mf15Status last_status();
uint64_t call_count();

/// running_bytes (session_state.cpp:8-17): the HCA layers' window + 2 * state bytes. running_bytes = n_hca *
/// (win_bytes + 2 * state_bytes).
uint64_t blood_running_bytes(uint64_t win_bytes, uint64_t state_bytes, uint64_t n_hca);

/// running_restored (session_state.cpp:43-52): the running restore. ok / error_code (1 = checkpoint exceeds valid
/// cells), cells_valid_out (0 on failure, pos on success).
struct RunningRestoredCheck { bool ok; int error_code; int64_t cells_valid_out; };
RunningRestoredCheck blood_running_restored_validate(int64_t pos, int64_t cells_valid);

/// cells_bytes (session_state.cpp:60-73): the cached cells. cells_bytes = n_dsa * positions * (dsa_r + idx_r) + n_hca
/// * (positions / ratio + 1) * hca_r (0 if positions <= 0).
uint64_t blood_cells_bytes(int64_t positions, uint64_t hca_r, uint64_t dsa_r, uint64_t idx_r, uint64_t n_dsa,
                           uint64_t n_hca, uint64_t ratio);

/// can_copy_cells_from (session_state.cpp:75-94): the positional cache copy check. ok / error_code (1 = the two
/// sessions do not match).
struct CanCopyCellsCheck { bool ok; int error_code; };
CanCopyCellsCheck blood_can_copy_cells_from(int64_t positions, int64_t context, int64_t cells_valid, int64_t backed,
                                            bool nc_match, bool split_match, bool cut_match, bool hca_size_match,
                                            bool dsa_size_match);

/// save_cells (session_state.cpp:144-194): the save cells sizing. ok / error_code (1 = positions past context),
/// dsa_k_bytes (n_dsa * positions * dsa_r), dsa_v_bytes (n_dsa * positions * idx_r), hca_pooled_bytes (n_hca *
/// (positions / ratio + 1) * hca_r).
struct SaveCellsCheck { bool ok; int error_code; uint64_t dsa_k_bytes; uint64_t dsa_v_bytes; uint64_t hca_pooled_bytes; };
SaveCellsCheck blood_save_cells_positions(int64_t positions, int64_t context, uint64_t dsa_r, uint64_t idx_r,
                                          uint64_t hca_r, uint64_t ratio, uint64_t n_dsa, uint64_t n_hca);

/// trim_kv (session_state.cpp:441-477): the elastic KV trim. !elastic -> 0; target = keep <= kv_base ? kv_base :
/// min(context, (keep + kGrowPositions - 1) / kGrowPositions * kGrowPositions); backed <= target -> 0; freed = backed
/// - target.
struct TrimKvCheck { int64_t freed; int64_t target; };
TrimKvCheck blood_trim_kv(int64_t keep, int64_t kv_base, int64_t context, int64_t backed, int64_t kGrowPositions,
                          bool elastic);

}  // namespace basalt::core::mf15
