#pragma once
// MF4: the Gemma 4 / Muse session lifecycle state machine in pure Blood (blood_m193.dll
// mf4_session_lifecycle), consumed by the stock gemma4 session_state.cpp / session_decode.cpp under
// BLOOD_MF4_SESSION_LIFECYCLE=1. Blood is the decision-maker for the conversation checkpoint-restore state
// machine -- the checkpoint validation, the sliding-window ring checkpoint region (the ring wrap), the restore
// state reset, the cells copy plan (the slot reuse / positional cache compatibility), the cell bytes / format
// and the decode-window start validation; C keeps the device memory, the CUDA streams and the model state.
// Compile macro BLOOD_MF4_SESSION_LIFECYCLE ON + runtime env OFF keeps the full stock policy; a missing DLL or
// a Blood error falls back to stock (safe). This is modularised business logic (the lifecycle state machine),
// not a small arithmetic shim.
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf4 {

/// True when BLOOD_MF4_SESSION_LIFECYCLE=1. Default off keeps the stock gemma4 session lifecycle policy.
bool blood_mf4_enabled();

/// The typed run status of the last mf4_session_lifecycle call (M281 pattern): Ok on a clean Blood result;
/// DllFail / BloodErr / Truncated / Exc / Unsupported mean "fall back to stock". Unsupported (rc = 2) is the
/// typed fallback for a decision the Blood cannot make exactly -- it falls back to stock and, unlike Ok, is NOT
/// counted as success by call_count.
enum class Mf4Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported };
Mf4Status last_status();
uint64_t call_count();

/// The flat mirror of the running_state ring checkpoint region (session_state.cpp:37-44).
struct RingRegion {
    int64_t first = 0, run = 0;
    int n_regions = 0;
    uint64_t off1 = 0, size1 = 0, off2 = 0, size2 = 0;
};
/// The flat mirror of the running_restored reset (session_state.cpp:59-66).
struct RestoreReset {
    int64_t cells_valid = 0, hist_resize = 0;
    int win_rows = 0, ds_pending = 0;
    bool stale = false;
    int error = 0;
};

/// checkpoint_validate (running_state, session_state.cpp:18-24) -> error code (0 ok, 1 pos bounds / cells_valid,
/// 2 stale, 3 rings moved on > k_chunk, 4 checkpoint past the session's position).
int blood_checkpoint_validate(int64_t pos, int64_t context, int64_t cells_valid, int64_t hist_size, int k_chunk,
                              bool stale, bool save);
/// ring_checkpoint (running_state ring region, session_state.cpp:37-44): the ring wrap region. held_only (cs != 0):
/// the ring maps only the held positions (pos < window -> one region cells 0..pos-1); cs == 0 (held_only false):
/// always the wrap (two regions).
RingRegion blood_ring_checkpoint(int64_t pos, int64_t window, int64_t cap, int64_t cs, bool held_only);
/// restore_reset (running_restored, session_state.cpp:59-66): the restore state reset.
RestoreReset blood_restore_reset(int64_t pos, int64_t cells_valid);
/// cells_copy_plan (cells_plan, session_state.cpp:69-87): the slot reuse / positional cache compatibility.
bool blood_cells_copy_plan(int64_t positions, int64_t context, int64_t cells_valid, int64_t cap, bool pooled_empty,
                           int64_t pooled_backed);
/// cell_bytes (session_state.cpp:118 + kernels.hpp:55 kv_row_bytes): n_kv * kv_row_bytes(hd, kv_type).
uint64_t blood_cell_bytes(int n_kv, int hd, int kv_type);
/// cell_format (session_internal.hpp:175): F4 -> 5, F8 -> 1, F16 -> 3.
int blood_cell_format(int kv_type);
/// decode_window_validate (session_decode.cpp:12-13 window start): pos < 0 || pos > cells_valid -> 1; stale &&
/// pos > 0 -> 2; else 0.
int blood_decode_window_validate(int64_t pos, int64_t cells_valid, bool stale);

}  // namespace basalt::core::mf4
