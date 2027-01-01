#pragma once
// MF28: the DeepSeek v4 prefill host scheduling in pure Blood (blood_m193.dll mf28_deepseek41_prefill_scheduling),
// consumed by the stock deepseek41 prefill_plan.hpp engram_stripe + prefill.cpp run's cut scheduling / init's
// stage_raw_bytes + prefill_ffn.cpp iq_layer / max_rows / all_vram_iq gate under
// BLOOD_MF28_DEEPSEEK41_PREFILL_SCHEDULING=1. Blood is the decision-maker for the DeepSeek v4 prefill host scheduling
// -- the engram stripe (the Engram scratch rows' stripe width), the prefill cut (far_below's cut_ = (pos0 + n +
// rows_after) - (n_layers - yl) * (window - 1) - window; left_rows_ = cut_ > pos0), the prefill_ffn iq layer gate
// (has_iq_ && iq_prefill_allowed(...) && iq::supported(...)), the prefill stage rows (stage_rows: experts == 384 &&
// n_used == 6 && chunk == kHomeChunk -> 3 * kHomeChunk / 2; else rows = chunk * n_used, least = kShortChunk * n_used,
// rows < least ? least : rows > kStageRows ? kStageRows : rows), the prefill stage raw bytes (cap * n_cols * row_bytes)
// and the prefill_ffn all-VRAM IQ gate (!has_iq || !has_tier || has_share || il < tier_lo -> false; else proceed to the
// per-expert check); C keeps the actual device launches / OS IO (the cudaMalloc / cudaMemcpy / cudaMemset / the MMQ
// products / the STQ reads / the expert tier / the engram dequant / the attention / the MoE / the gemm / the matmul).
// This is the DeepSeek v4 prefill host scheduling (the deepseek41 prefill, BEYOND MF21's session_state / session_decode
// / session_prompt and beyond M253 / M256's prefill_plan.hpp blood bridge); MF21 did the DeepSeek v4 session lifecycle,
// M253 / M256 did the prefill_plan.hpp blood bridge, this is the DeepSeek v4 prefill host scheduling. Focus coherent
// host path, don't duplicate MF5b (loader pack geometry) / MF6 (GPU-mode split) / MF21 (session lifecycle) / M253 / M256
// (prefill_plan.hpp blood bridge). Geometry only -- the formulas are geometry-driven, not pack-driven; the DeepSeek v4
// pack (DeepSeek-V4.1-Flash-1214-UD-IQ1_M, huge) is read-only metadata (not loaded). No CUDA kernel / device IO
// Source provenance comment omitted.
// ON + runtime env OFF keeps the full stock formula; a missing DLL or a Blood error falls back to stock (safe).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf28 {

/// True when BLOOD_MF28_DEEPSEEK41_PREFILL_SCHEDULING=1. Default off keeps the stock DeepSeek v4 prefill host
/// scheduling.
bool blood_mf28_enabled();

/// The typed run status of the last mf28_deepseek41_prefill_scheduling call (M281 pattern): Ok on a clean Blood result;
/// DllFail / BloodErr / Truncated / Exc / Unsupported mean "fall back to stock". Unsupported (rc = 2) is the typed
/// fallback for a decision the Blood cannot make exactly -- it falls back to stock and, unlike Ok, is NOT counted as
/// success by call_count.
enum class Mf28Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported };
Mf28Status last_status();
uint64_t call_count();

/// engram_stripe (prefill_plan.hpp:22-24): min(cap, max(1, cap / (5 * kSharedRows)) * kSharedRows) (the Engram scratch
/// rows' stripe width; kSharedRows = 1024).
uint64_t blood_engram_stripe(uint64_t cap);

/// prefill_cut (prefill.cpp:209-210): cut = far_below(pos0 + n + rows_after, n_layers, yl, window) = (pos0 + n +
/// rows_after) - (n_layers - yl) * (window - 1) - window; left_rows = cut > pos0 (the prefill cut scheduling: the first
/// position that stops a read's rows short of the last layers).
struct PrefillCutCheck { uint64_t cut; uint64_t left_rows; };
PrefillCutCheck blood_prefill_cut(int64_t pos0, int64_t n, int64_t rows_after, int64_t n_layers, int64_t yl,
                                  int64_t window);

/// prefill_ffn iq layer (prefill_ffn.cpp:53-56): has_iq && iq_allowed && iq_supported -> 1 (the layer runs the IQ path);
/// else 0.
uint64_t blood_prefill_ffn_iq_layer(bool has_iq, bool iq_allowed, bool iq_supported);

/// prefill stage rows (prefill_plan.hpp:330-342): experts == 384 && n_used == 6 && chunk == kHomeChunk (8192) -> 3 *
/// kHomeChunk / 2 = 12288; else rows = chunk * n_used, least = kShortChunk (1024) * n_used, rows < least ? least : rows
/// > kStageRows (16384) ? kStageRows : rows ((token, slot) rows one expert launch of a chunk handles).
uint64_t blood_prefill_stage_rows(uint64_t n_used, uint64_t chunk, uint64_t experts);

/// prefill stage raw bytes (prefill.cpp:157): cap * n_cols * row_bytes (the Engram rows staged for the card to expand).
uint64_t blood_prefill_stage_raw_bytes(uint64_t cap, uint64_t n_cols, uint64_t row_bytes);

/// prefill_ffn all-VRAM IQ gate (prefill_ffn.cpp:68-71): !has_iq || !has_tier || has_share || il < tier_lo -> 0 (false,
/// the layer is not all-VRAM IQ); else 1 (proceed to the per-expert check).
uint64_t blood_prefill_ffn_all_vram_iq_gate(bool has_iq, bool has_tier, bool has_share, uint64_t il, uint64_t tier_lo);

}  // namespace basalt::core::mf28
