#pragma once
// MF13: the Qwen3.8 dense runtime session state / continuation / cache lifecycle in pure Blood (blood_m193.dll
// mf13_dense_session_state), consumed by the stock dense:: Session (src/dense/session_state.cpp running_state /
// running_restored / cells_plan + session_decode.cpp decode_window + session.cpp init_state + session_internal.hpp
// max_window) under BLOOD_MF13_DENSE_SESSION_STATE=1. Blood is the decision-maker for the dense session's state /
// continuation / cache lifecycle -- the running state's checkpoints (the recurrent state, the drafter's state, the
// block drafter's ring), the restore (its head must match the position, else the cells are dropped), the cells copy
// plan (two sessions of the same model, same drafter, same block, same dctx cap), the decode window validation (a
// window of 1..kWindow rows within the context), the session's device bytes (the GDN recurrent state + the block
// drafter's ring, less the alt card's share) and the max window; C keeps the GPU kernel / launch and the OS IO.
// This is the dense:: session state / continuation / cache lifecycle (the dense stack's session, not the core
// ElasticArray / KvPool which are already in Blood as m248_kv_admission / m228_pool_policy); MF11 did the Qwen3.5 /
// Qwen3.8 dense loader memory plan / sizing, this is the dense session's state / continuation / cache lifecycle.
// Compile macro BLOOD_MF13_DENSE_SESSION_STATE ON + runtime env OFF keeps the full stock formula; a missing DLL or
// a Blood error falls back to stock (safe).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf13 {

/// True when BLOOD_MF13_DENSE_SESSION_STATE=1. Default off keeps the stock dense session state / continuation / cache lifecycle.
bool blood_mf13_enabled();

/// The typed run status of the last mf13_dense_session_state call (M281 pattern): Ok on a clean Blood result;
/// DllFail / BloodErr / Truncated / Exc / Unsupported mean "fall back to stock". Unsupported (rc = 2) is the
/// typed fallback for a decision the Blood cannot make exactly -- it falls back to stock and, unlike Ok, is NOT
/// counted as success by call_count.
enum class Mf13Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported };
Mf13Status last_status();
uint64_t call_count();

/// running_state (session_state.cpp:15-57): the running state's checkpoints. ok / error_code (1 = checkpoint past
/// valid KV cells), valid (clamp(pos - dctx_from, 0, min(W, pos))), gdn_bytes (n_gdn * gdn_floats * 4),
/// drafter_bytes (n_embd * 4).
struct RunningStateCheck { bool ok; int error_code; int64_t valid; uint64_t gdn_bytes; uint64_t drafter_bytes; };
RunningStateCheck blood_running_state_validate(int64_t pos, int64_t cells_valid, uint64_t n_gdn, uint64_t gdn_floats,
                                                uint64_t n_embd, bool block, int64_t dflash_window, int64_t dctx_cap,
                                                int64_t dctx_from);

/// running_restored (session_state.cpp:59-83): the restore. ok / error_code (1 = its head does not match the
/// position), cells_valid_out (0 on failure, pos on success), dctx_from (pos on failure, pos - h3 on success).
struct RestoredCheck { bool ok; int error_code; int64_t cells_valid_out; int64_t dctx_from; };
RestoredCheck blood_running_restored_validate(int64_t pos, int64_t cells_valid, int64_t h1, int64_t h3, int64_t W,
                                               bool coordinates, int64_t h7);

/// cells_plan (session_state.cpp:85-88): the cells copy plan. ok / error_code (1 = the two sessions do not match).
struct CellsPlanCheck { bool ok; int error_code; };
CellsPlanCheck blood_cells_plan_validate(int64_t positions, int64_t from_cells_valid, int64_t max_context,
                                          bool drafter_match, bool block_match, bool dctx_cap_match);

/// decode_window (session_decode.cpp:8-12): the decode window validation. ok / error_code (1 = a decode window of
/// N rows, 2 = the window passes the context), kv_back_pos (pos + n_tokens).
struct DecodeWindowCheck { bool ok; int error_code; int64_t kv_back_pos; };
DecodeWindowCheck blood_decode_window_validate(int64_t n_tokens, int64_t pos, int64_t max_context, int64_t kWindow);

/// session_device_bytes (session.cpp:9-29): the session's device state on the card. dev_bytes = session_bytes_val
/// - (alt ? 0 : ng * gdn_floats * 4) + blockbytes.
uint64_t blood_session_device_bytes(uint64_t session_bytes_val, bool alt, uint64_t ng, uint64_t gdn_floats,
                                     uint64_t blockbytes);

/// max_window (session_internal.hpp:55-57): block_or_drafter ? clamp(spec, 1, kWindow) : 1.
int blood_max_window(bool block_or_drafter, int64_t spec, int64_t kWindow);

}  // namespace basalt::core::mf13
