#pragma once
// MF61: the ERNIE55 dspark.cpp host lifecycle/ownership/scheduling in pure Blood (blood_m193.dll
// mf61_ernie55_dspark_host), consumed by the stock ernie55 dspark.cpp (the ErnieDsparkDrafter class: device_weight_bytes,
// feature_floats, host_bytes, open_window, feature_slot, forget_from, inject_device) under
// BLOOD_MF61_ERNIE55_DSPARK_HOST=1. Blood is the decision-maker for the ERNIE55 dspark.cpp host
// lifecycle/ownership/scheduling (BEYOND MF60's session.cpp + MF53's model.cpp/adapter.cpp + MF54's memory_plan.cpp +
// MF41's pack.cpp + MF44's session_ring.cpp + MF9's context_policy.hpp + MF15's session_state.cpp + MF18's
// session_decode/forward/prompt.cpp). The ERNIE55 dspark.cpp: the device weight bytes (tensors_bytes_sum + n_stages *
// cap * blob_bytes + kDsparkScratchBytes, checked mul + add); the feature floats (target_layers * n_embd, checked mul);
// the host bytes (markov_w1_size * 2 + experts_bytes, checked mul + add); the dspark window open (next_win >=
// windows_size ? -1 : next_win); the feature slot (first matching ordered target layer index, or -1); the forget from (pos <=
// ctx_start ? pos : (pos < ctx_end ? pos : ctx_end)); the inject device (ctx_end - ctx_start > kDsparkWinCap ? ctx_end
// - kDsparkWinCap : ctx_start). The stock consumer is src/models/ernie55/dspark.cpp. Guarded versioned ABI
// (Mf57To59CheckedAbi from mf57_59_checked_abi.hpp -- same header MF57/58/59/60 use), runtime default OFF
// (BLOOD_MF61_ERNIE55_DSPARK_HOST), macro ON/OFF/ZERO, thread registration + both native/Blood traps, bounded error 512
// bytes, per-mode output 8 bytes. No GPU/real model/production/BF16/CUDA/download/push. ERNIE weights verified
// but do not load (synthetic metadata fixtures only). Don't duplicate MF60/MF53/MF54/MF41/MF44/MF9/MF15/MF18. Pure Blood
// output actually consumed (the blood result is used when Ok; else stock).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf61 {

/// True when BLOOD_MF61_ERNIE55_DSPARK_HOST=1. Default off (ZERO) keeps the stock ERNIE55 dspark.cpp host
/// lifecycle/ownership/scheduling.
bool blood_mf61_enabled();

/// The typed run status of the last mf61_ernie55_dspark_host call (guarded versioned ABI): Ok on a clean Blood result;
/// DllFail / BloodErr / Truncated / Exc / Unsupported / AbiMismatch / Disabled / ThreadFail / Trap / InvalidOutput mean
/// "fall back to stock". thread_local Mf61Status (each thread's last_status is its own).
enum class Mf61Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported, AbiMismatch, Disabled, ThreadFail, Trap, InvalidOutput };
Mf61Status last_status();
uint64_t call_count();

/// dspark.cpp:292-309 device_weight_bytes: tensors_bytes_sum + n_stages * cap * blob_bytes + kDsparkScratchBytes.
/// Checked mul (n_stages * cap * blob_bytes) + checked add (+ kDsparkScratchBytes). Overflow -> typed rejection.
uint64_t blood_device_weight_bytes_validate(uint64_t tensors_bytes_sum, uint64_t n_stages, uint64_t cap,
                                             uint64_t blob_bytes, uint64_t kDsparkScratchBytes);

/// dspark.cpp:322 feature_floats: target_layers * n_embd. Checked mul. Overflow -> typed rejection.
uint64_t blood_feature_floats_validate(uint64_t target_layers, uint64_t n_embd);

/// dspark.cpp:326-328 host_bytes: markov_w1_size * 2 + experts_bytes. Checked mul + checked add. Overflow -> typed rejection.
uint64_t blood_host_bytes_validate(uint64_t markov_w1_size, uint64_t experts_bytes);

/// dspark.cpp:311-314 open_window: next_win >= windows_size -> -1 (no window); else next_win.
int64_t blood_open_window_validate(uint64_t next_win, uint64_t windows_size);

/// dspark.cpp:316-320 feature_slot: first exact match in ordered target layer IDs; else -1. ABI version 2.
int64_t blood_feature_slot_validate(int layer, const std::vector<int>& target_layers);

/// dspark.cpp:330-339 forget_from: pos <= ctx_start -> pos (new ctx_end = pos); else if pos < ctx_end -> pos; else ctx_end.
int64_t blood_forget_from_validate(uint64_t pos, uint64_t ctx_start, uint64_t ctx_end);

/// dspark.cpp:387 inject_device: ctx_end - ctx_start > kDsparkWinCap -> ctx_end - kDsparkWinCap (new ctx_start); else ctx_start.
int64_t blood_inject_device_validate(uint64_t ctx_end, uint64_t ctx_start, uint64_t kDsparkWinCap);

}  // namespace basalt::core::mf61