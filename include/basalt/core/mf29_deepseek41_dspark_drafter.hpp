#pragma once
// MF29: the DeepSeek v4 dspark drafter actual nonCUDA host state/control in pure Blood (blood_m193.dll
// mf29_deepseek41_dspark_drafter), consumed by the stock deepseek41 dspark.cpp DsparkDrafter::create dims /
// feature_floats / open_window / inject ring + dspark_load.cpp kept_experts keep under
// BLOOD_MF29_DEEPSEEK41_DSPARK_DRAFTER=1. Blood is the decision-maker for the DeepSeek v4 dspark drafter actual nonCUDA
// host state/control -- the create dims (n_win = max(windows, 1); batch_cap = clamp(n_win, 1, kDsparkMaxBatchSlots);
// mws_rows = min(batch_cap * kT, 20)), the feature floats (kN * target_layers.size()), the open window (opened <
// ring_pos.size() ? opened++ : -1), the inject ring (ring_pos[p % kWindowSlots] = p where p = pos0 + r + j), the
// inject_device validate (w < 0 || w >= ring_size -> error "dspark inject_device: window out of range"; n_rows < 1 ->
// return true) and the kept experts keep (keep = why_empty && asked > 0 && asked < kExperts ? asked : kExperts); C keeps
// the actual device launches / OS IO (the cudaMalloc / cudaMemset / cudaFree / cudaEventRecord / cudaStreamWaitEvent /
// dspark_block_inputs / hc_mixes / rms_norm_rows / hc_pre_rms_norm / native_quantize_q8_1 / native_mmvq / dspark_kv_rope
// / q_path / sparse_mqa / attn_out_q8 / hc_post / router / dspark_moe_group / dspark_moe_gate_up_grouped /
// dspark_moe_down_grouped / native_mxfp8_mmvq_pair / inject_staged / dspark_fill_positions / project / ring_of). This is
// the DeepSeek v4 dspark drafter actual nonCUDA host state/control (the deepseek41 dspark, BEYOND MF21's session_state /
// session_decode / session_prompt and MF28's prefill host scheduling); MF21 did the DeepSeek v4 session lifecycle, MF28
// did the DeepSeek v4 prefill host scheduling, this is the DeepSeek v4 dspark drafter actual nonCUDA host state/control.
// Focus meaningful stock caller logic, validate boundaries, fallback and exact side effects, CPU-only source geometry.
// Don't duplicate MF5b (loader pack geometry) / MF6 (GPU-mode split) / MF21 (session lifecycle) / MF28 (prefill host
// scheduling). The DeepSeek v4 pack (DeepSeek-V4.1-Flash-1214-UD-IQ1_M, huge) is read-only metadata (not loaded). No
// Source provenance comment omitted.
// BLOOD_MF29_DEEPSEEK41_DSPARK_DRAFTER ON + runtime env OFF keeps the full stock formula; a missing DLL or a Blood error
// falls back to stock (safe).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf29 {

/// True when BLOOD_MF29_DEEPSEEK41_DSPARK_DRAFTER=1. Default off keeps the stock DeepSeek v4 dspark drafter actual
/// nonCUDA host state/control.
bool blood_mf29_enabled();

/// The typed run status of the last mf29_deepseek41_dspark_drafter call (M281 pattern): Ok on a clean Blood result;
/// DllFail / BloodErr / Truncated / Exc / Unsupported mean "fall back to stock". Unsupported (rc = 2) is the typed
/// fallback for a decision the Blood cannot make exactly -- it falls back to stock and, unlike Ok, is NOT counted as
/// success by call_count.
enum class Mf29Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported };
Mf29Status last_status();
uint64_t call_count();

/// DsparkDrafter::create dims (dspark.cpp:41-44): n_win = max(windows, 1); batch_cap = clamp(n_win, 1,
/// kDsparkMaxBatchSlots = 8); mws_rows = min(batch_cap * kT, 20) (kT = kDsparkBlock = 5).
struct DsparkCreateDimsCheck { uint64_t n_win; uint64_t batch_cap; uint64_t mws_rows; };
DsparkCreateDimsCheck blood_dspark_create_dims(int64_t windows);

/// DsparkDrafter::feature_floats (dspark.cpp:54): kN * target_layers.size() (kN = 5120).
uint64_t blood_dspark_feature_floats(uint64_t n_target_layers);

/// DsparkDrafter::open_window (dspark.cpp:108): opened < ring_pos.size() ? opened : -1 (the next window slot, or -1 when
/// the ring is full).
int64_t blood_dspark_open_window(int64_t opened, int64_t ring_size);

/// DsparkDrafter::inject ring (dspark.cpp:130-133): p = pos0 + r + j; ring_slot = p % kWindowSlots; ring_val = p (the
/// inject ring: ring_pos[p % kWindowSlots] = p).
struct DsparkInjectRingCheck { uint64_t p; uint64_t ring_slot; uint64_t ring_val; };
DsparkInjectRingCheck blood_dspark_inject_ring(int64_t pos0, int64_t r, int64_t j, uint64_t k_window_slots);

/// DsparkDrafter::inject_device validate (dspark.cpp:145-149): w < 0 || w >= ring_size -> error_code 1 Error "dspark
/// inject_device: window out of range"; n_rows < 1 -> ok (return true); else ok.
struct DsparkInjectDeviceValidateCheck { bool ok; int error_code; };
DsparkInjectDeviceValidateCheck blood_dspark_inject_device_validate(int64_t w, int64_t ring_size, int64_t n_rows);

/// DsparkDrafter::Impl::kept_experts keep (dspark_load.cpp:125): keep = why_empty && asked > 0 && asked < kExperts ?
/// asked : kExperts (the experts each stage keeps: the ranking's most routed, every one without a ranking that reads;
/// kExperts = 128).
uint64_t blood_dspark_kept_experts_keep(bool why_empty, int64_t asked, int64_t k_experts);

}  // namespace basalt::core::mf29
