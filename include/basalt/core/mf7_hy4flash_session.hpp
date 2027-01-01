#pragma once
// MF7: the Hy4-flash session state machine / KV pool planning in pure Blood (blood_m193.dll
// mf7_hy4flash_session), consumed by the stock hy4flash session_state.cpp (kv_fits_after, kv_trim, running_state,
// cells_bytes, save_cells, can_copy_cells_from) under BLOOD_MF7_HY4FLASH_SESSION=1. Blood is the decision-maker for
// the multi-slot / multi-card session control/planning -- the KV fit grow (the growth + the drafter bytes), the KV
// trim state (backed / cells_valid), the running-checkpoint validation, the cells bytes, the save-cells sizing (the
// pooled keys) and the cells-copy compatibility; C keeps the device memory, the CUDA streams and the model state.
// This is the Hy4-flash session control/planning (the session state machine), not covered by M265 (DeepSeek v4) and
// not the tier rules. Compile macro BLOOD_MF7_HY4FLASH_SESSION ON + runtime env OFF keeps the full stock formula;
// a missing DLL or a Blood error falls back to stock (safe).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf7 {

/// True when BLOOD_MF7_HY4FLASH_SESSION=1. Default off keeps the stock hy4flash session state machine.
bool blood_mf7_enabled();

/// The typed run status of the last mf7_hy4flash_session call (M281 pattern): Ok on a clean Blood result;
/// DllFail / BloodErr / Truncated / Exc / Unsupported mean "fall back to stock". Unsupported (rc = 2) is the
/// typed fallback for a decision the Blood cannot make exactly -- it falls back to stock and, unlike Ok, is NOT
/// counted as success by call_count.
enum class Mf7Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported };
Mf7Status last_status();
uint64_t call_count();

/// The KV trim state (session_state.cpp:27-28 kv_trim): {backed = max(positions, 0), cells_valid = min(cells_valid, backed)}.
struct KvTrimState { int64_t backed = 0, cells_valid = 0; };
/// The save-cells sizing (session_state.cpp:285-298 save_cells): {pools, k_bytes, p_bytes, pooled_backed}.
struct SaveCellsSizing { uint64_t pools = 0, k_bytes = 0, p_bytes = 0, pooled_backed = 0; };

/// kv_fits_grow (session_state.cpp:48-50 kv_fits_after): grow = positions > backed ? growth : 0; + (positions >
/// backed && backed == 0 && dfly && is_head_card && unmapped == 0 ? drafter_bytes : 0).
uint64_t blood_kv_fits_grow(int64_t positions, int64_t backed, bool dfly, bool is_head_card, uint64_t unmapped,
                            uint64_t drafter_bytes, uint64_t growth);
/// kv_trim_state (session_state.cpp:27-28 kv_trim): {backed = max(positions, 0), cells_valid = min(cells_valid, backed)}.
KvTrimState blood_kv_trim_state(int64_t positions, int64_t backed, int64_t cells_valid);
/// running_checkpoint_validate (session_state.cpp:174-185 running_state) -> error code (0 ok, 1 pos bounds,
/// 2 dormant slot, 3 rings moved on > kSwaStep, 4 checkpoint past the session's position, 5 invalid checkpoint positions).
int blood_running_checkpoint_validate(int64_t pos, int64_t context, int64_t hist_size, int k_swa_step, int64_t cells_valid,
                                      bool save, bool active_state);
/// cells_bytes (session_state.cpp:219-223 + context_policy.hpp:45 cache_bytes): sparse_layers * (positions *
/// kv_row_bytes + (positions / kPoolSize + 1) * kPoolRowBytes).
uint64_t blood_cells_bytes(int64_t positions, int64_t sparse_layers, uint64_t kv_row_bytes, uint64_t k_pool_size,
                           uint64_t k_pool_row_bytes);
/// save_cells_sizing (session_state.cpp:285-298 save_cells): {pools = positions / idx_pool + 1, k_bytes = positions *
/// sparse_row_bytes, p_bytes = pools * idx_dim * 2, pooled_backed = min(p_bytes, pool_backed)} where pool_backed =
/// pool_backed_bytes(backed_) = backed_ * pool_cell.
SaveCellsSizing blood_save_cells_sizing(int64_t positions, uint64_t sparse_row_bytes, uint64_t idx_pool, uint64_t idx_dim,
                                        uint64_t pool_backed);
/// can_copy_cells (session_state.cpp:225-235 can_copy_cells_from): positions < 0 || positions > context || positions
/// > backed || positions > cells_valid || !split_match || !cut_match -> false; else true.
bool blood_can_copy_cells(int64_t positions, int64_t context, int64_t backed, int64_t cells_valid, bool split_match,
                          bool cut_match);

}  // namespace basalt::core::mf7
