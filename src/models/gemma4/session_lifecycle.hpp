// include/basalt/models/gemma4/session_lifecycle.hpp - the MF4 Gemma 4 / Muse session lifecycle state machine
// consumer dispatch. The stock gemma4 session_state.cpp (running_state / running_restored / cells_plan /
// cell_bytes / save_cells / restore_cells) and session_decode.cpp (the decode-window start) call these mf4_*
// free functions, which decide the conversation checkpoint-restore state machine in pure Blood under
// BLOOD_MF4_SESSION_LIFECYCLE=1 (mf4_session_lifecycle), falling back to the stock formula on a missing DLL /
// Blood error. This is modularised business logic (the lifecycle state machine), not a small arithmetic shim.
#pragma once

#include "basalt/core/mf4_session_lifecycle.hpp"

#include <algorithm>
#include <cstdint>

namespace basalt::models::gemma4 {

using basalt::core::mf4::RingRegion;
using basalt::core::mf4::RestoreReset;

// KvType (kernels.hpp:49): F16 = 0, F8 = 1, F4 = 2. cell_format (session_internal.hpp:175): F4 -> 5, F8 -> 1,
// F16 -> 3. kv_row_bytes (kernels.hpp:55): F4 ? hd/2 + hd/16 : F8 ? hd : hd*2.

/// checkpoint_validate (running_state, session_state.cpp:18-24) -> error code (0 ok, 1 pos bounds / cells_valid,
/// 2 stale, 3 rings moved on > k_chunk, 4 checkpoint past the session's position).
inline int mf4_checkpoint_validate(int64_t pos, int64_t context, int64_t cells_valid, int64_t hist_size, int k_chunk,
                                   bool stale, bool save) {
#ifdef BLOOD_MF4_SESSION_LIFECYCLE
    if (basalt::core::mf4::blood_mf4_enabled()) {
        int e = basalt::core::mf4::blood_checkpoint_validate(pos, context, cells_valid, hist_size, k_chunk, stale, save);
        if (basalt::core::mf4::last_status() == basalt::core::mf4::Mf4Status::Ok) return e;
    }
#endif
    if (pos < 0 || pos > context || (save && pos > cells_valid)) return 1;
    if (save && stale) return 2;
    if (save && hist_size - pos > k_chunk) return 3;
    if (save && pos > hist_size) return 4;
    return 0;
}

/// ring_checkpoint (running_state ring region, session_state.cpp:37-44). held_only (cs != 0): the ring maps only
/// the held positions (pos < window -> one region cells 0..pos-1); cs == 0 (held_only false): always the wrap.
inline RingRegion mf4_ring_checkpoint(int64_t pos, int64_t window, int64_t cap, int64_t cs, bool held_only) {
#ifdef BLOOD_MF4_SESSION_LIFECYCLE
    if (basalt::core::mf4::blood_mf4_enabled()) {
        auto r = basalt::core::mf4::blood_ring_checkpoint(pos, window, cap, cs, held_only);
        if (basalt::core::mf4::last_status() == basalt::core::mf4::Mf4Status::Ok) return r;
    }
#endif
    RingRegion r;
    if (held_only && pos < window) {   // the ring maps only the held positions: cells 0 .. pos - 1 (one region).
        r.first = 0; r.run = pos; r.n_regions = 1;
        r.off1 = 0; r.size1 = (uint64_t) pos * (uint64_t) cs; r.off2 = 0; r.size2 = 0;
        return r;
    }
    r.first = ((pos - window) % cap + cap) % cap;
    r.run = std::min<int64_t>(window, cap - r.first);
    r.n_regions = 2;
    r.off1 = (uint64_t) r.first * (uint64_t) cs;
    r.size1 = (uint64_t) r.run * (uint64_t) cs;
    r.off2 = 0;
    r.size2 = (uint64_t) (window - r.run) * (uint64_t) cs;
    return r;
}

/// restore_reset (running_restored, session_state.cpp:59-66): pos < 0 || pos > cells_valid -> error; else
/// cells_valid = pos, hist_resize = pos, win_rows = 0, ds_pending = 0, stale = false.
inline RestoreReset mf4_restore_reset(int64_t pos, int64_t cells_valid) {
#ifdef BLOOD_MF4_SESSION_LIFECYCLE
    if (basalt::core::mf4::blood_mf4_enabled()) {
        auto r = basalt::core::mf4::blood_restore_reset(pos, cells_valid);
        if (basalt::core::mf4::last_status() == basalt::core::mf4::Mf4Status::Ok) return r;
    }
#endif
    RestoreReset r;
    if (pos < 0 || pos > cells_valid) {
        r.error = 1; r.cells_valid = cells_valid; r.hist_resize = 0; r.win_rows = 0; r.ds_pending = 0; r.stale = false;
        return r;
    }
    r.error = 0; r.cells_valid = pos; r.hist_resize = pos; r.win_rows = 0; r.ds_pending = 0; r.stale = false;
    return r;
}

/// cells_copy_plan (cells_plan, session_state.cpp:69-87): the slot reuse / positional cache compatibility.
inline bool mf4_cells_copy_plan(int64_t positions, int64_t context, int64_t cells_valid, int64_t cap, bool pooled_empty,
                                int64_t pooled_backed) {
#ifdef BLOOD_MF4_SESSION_LIFECYCLE
    if (basalt::core::mf4::blood_mf4_enabled()) {
        bool ok = basalt::core::mf4::blood_cells_copy_plan(positions, context, cells_valid, cap, pooled_empty, pooled_backed);
        if (basalt::core::mf4::last_status() == basalt::core::mf4::Mf4Status::Ok) return ok;
    }
#endif
    if (positions < 0 || positions > context || positions > cells_valid) return false;
    if (!pooled_empty && positions > pooled_backed) return false;
    if (positions > cap) return false;
    return true;
}

/// cell_bytes (session_state.cpp:118 + kernels.hpp:55 kv_row_bytes): n_kv * kv_row_bytes(hd, kv_type).
inline uint64_t mf4_cell_bytes(int n_kv, int hd, int kv_type) {
#ifdef BLOOD_MF4_SESSION_LIFECYCLE
    if (basalt::core::mf4::blood_mf4_enabled()) {
        uint64_t b = basalt::core::mf4::blood_cell_bytes(n_kv, hd, kv_type);
        if (basalt::core::mf4::last_status() == basalt::core::mf4::Mf4Status::Ok) return b;
    }
#endif
    int row = kv_type == 2 ? hd / 2 + hd / 16 : kv_type == 1 ? hd : hd * 2;   // F4=2, F8=1, F16=0.
    return (uint64_t) n_kv * (uint64_t) row;
}

/// cell_format (session_internal.hpp:175): F4 -> 5, F8 -> 1, F16 -> 3.
inline int mf4_cell_format(int kv_type) {
#ifdef BLOOD_MF4_SESSION_LIFECYCLE
    if (basalt::core::mf4::blood_mf4_enabled()) {
        int f = basalt::core::mf4::blood_cell_format(kv_type);
        if (basalt::core::mf4::last_status() == basalt::core::mf4::Mf4Status::Ok) return f;
    }
#endif
    return kv_type == 2 ? 5 : kv_type == 1 ? 1 : 3;
}

/// decode_window_validate (session_decode.cpp:12-13 window start): pos < 0 || pos > cells_valid -> 1; stale &&
/// pos > 0 -> 2; else 0.
inline int mf4_decode_window_validate(int64_t pos, int64_t cells_valid, bool stale) {
#ifdef BLOOD_MF4_SESSION_LIFECYCLE
    if (basalt::core::mf4::blood_mf4_enabled()) {
        int e = basalt::core::mf4::blood_decode_window_validate(pos, cells_valid, stale);
        if (basalt::core::mf4::last_status() == basalt::core::mf4::Mf4Status::Ok) return e;
    }
#endif
    if (pos < 0 || pos > cells_valid) return 1;
    if (stale && pos > 0) return 2;
    return 0;
}

}  // namespace basalt::models::gemma4
