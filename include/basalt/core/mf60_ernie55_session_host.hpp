#pragma once
// MF60: the ERNIE55 session.cpp host lifecycle/ownership/scheduling in pure Blood (blood_m193.dll
// mf60_ernie55_session_host), consumed by the stock ernie55 session.cpp (the ErnieSession class: init, init_card,
// set_card, hand_off, tier_reserve, prepare, max_window, window_limit, release, device_bias, device_mask, ensure_hist,
// flush_features) under BLOOD_MF60_ERNIE55_SESSION_HOST=1. Blood is the decision-maker for the ERNIE55 session.cpp
// host lifecycle/ownership/scheduling (BEYOND MF53's model.cpp/adapter.cpp + MF54's memory_plan.cpp + MF41's pack.cpp
// + MF44's session_ring.cpp + MF9's context_policy.hpp + MF15's session_state.cpp + MF18's session_decode/forward/
// prompt.cpp). The ERNIE55 session.cpp: the card count (cards > 1 -> 2; else 1); the split (nc > 1); the max window
// (spec < 2 -> 1; else clamp(spec, 1, kMaxDecodeWindow)); the window limit (max_window <= 1 -> 0; rem = ratio - pos %
// ratio; return rem < kMaxDecodeWindow ? rem : 0); the history cap (elems <= d_hist_cap -> 0 (no realloc); cap =
// max(elems, d_hist_cap * 2)); the feature flush q (!drafter || feat_n <= 0 -> 0 (true); q = clamp(upto - feat_pos0, 0,
// feat_n); if q <= 0 -> 0 (true); return q); the hand-off bytes (T * kHcMult * n_embd * sizeof(float)). The stock
// consumer is src/models/ernie55/session.cpp. Guarded versioned ABI (MfCheckedAbi from mf39_40_checked_abi.hpp -- same
// header MF48/MF53/MF54/MF57/MF58/MF59 use), runtime default OFF (BLOOD_MF60_ERNIE55_SESSION_HOST), macro ON/OFF/ZERO,
// thread registration + both native/Blood traps, bounded error 512 bytes, per-mode output 8 bytes. No GPU/real model/
// production/BF16/CUDA/download/push. ERNIE weights verified but do not load (synthetic metadata fixtures
// only). Don't duplicate MF53/MF54/MF41/MF44/MF9/MF15/MF18. Pure Blood output actually consumed (the blood result is
// used when Ok; else stock).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf60 {

/// True when BLOOD_MF60_ERNIE55_SESSION_HOST=1. Default off (ZERO) keeps the stock ERNIE55 session.cpp host
/// lifecycle/ownership/scheduling.
bool blood_mf60_enabled();

/// The typed run status of the last mf60_ernie55_session_host call (guarded versioned ABI): Ok on a clean Blood result;
/// DllFail / BloodErr / Truncated / Exc / Unsupported / Disabled / ThreadFail / Trap / InvalidOutput mean "fall back to
/// stock". thread_local Mf60Status (each thread's last_status is its own).
enum class Mf60Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported, AbiMismatch, Disabled, ThreadFail, Trap, InvalidOutput };
Mf60Status last_status();
uint64_t call_count();

/// session.cpp:8 init: nc_ = cards > 1 ? 2 : 1 (the card count: 2 split / 1 single).
int64_t blood_init_card_count_validate(uint64_t cards);

/// session.cpp:9 init: split_ = nc > 1 (the split: 1 split / 0 no split).
int64_t blood_init_split_validate(uint64_t nc);

/// session.cpp:441-444 max_window: spec < 2 -> 1; else clamp(spec, 1, kMaxDecodeWindow).
int64_t blood_max_window_validate(uint64_t spec, uint64_t kMaxDecodeWindow);

/// session.cpp:446-451 window_limit: max_window <= 1 -> 0; rem = ratio - pos % ratio; return rem < kMaxDecodeWindow ? rem : 0.
int64_t blood_window_limit_validate(uint64_t max_window_le_1, uint64_t ratio, uint64_t pos, uint64_t kMaxDecodeWindow);

/// session.cpp:556-565 ensure_hist: elems <= d_hist_cap -> 0 (no realloc); cap = max(elems, d_hist_cap * 2).
int64_t blood_ensure_hist_validate(uint64_t elems, uint64_t d_hist_cap);

/// session.cpp:567-574 flush_features: !drafter || feat_n <= 0 -> 0 (true, no flush); q = clamp(upto - feat_pos0, 0,
/// feat_n); if q <= 0 -> 0 (true); return q.
int64_t blood_flush_features_validate(uint64_t drafter, uint64_t feat_n_le_0, uint64_t upto, uint64_t feat_pos0,
                                       uint64_t feat_n);

/// session.cpp:323 hand_off: bytes = T * kHcMult * n_embd * sizeof(float) = T * kHcMult * n_embd * 4.
uint64_t blood_hand_off_bytes_validate(uint64_t T, uint64_t kHcMult, uint64_t n_embd);

}  // namespace basalt::core::mf60