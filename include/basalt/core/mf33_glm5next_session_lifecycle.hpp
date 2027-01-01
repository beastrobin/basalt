#pragma once
// MF33: the GLM5Next session.cpp / session.hpp host lifecycle decisions in pure Blood (blood_m193.dll
// mf33_glm5next_session_lifecycle), consumed by the stock glm5next session.cpp (max_window, draft_begin, draft_end,
// running_state, running_restored, cells_bytes, can_copy_cells_from) under BLOOD_MF33_GLM5NEXT_SESSION_LIFECYCLE=1.
// Blood is the decision-maker for the GLM5Next session host lifecycle (the conversation's state: the three caches, a
// CUDA stream and the logits buffer; BEYOND MF8's session memory / cache planning (running_bytes mode 3), MF20's cache
// planning / decision (prefill_plan.hpp + cache_buf.cpp GlmCaches::alloc), MF25's forward.cpp). The host lifecycle
// decisions (the max_window, the draft_begin guard, the draft_end n, the running_state pos validate, the
// running_restored pos validate, the cells_bytes, the can_copy_cells_from validate); C keeps the actual device launches /
// OS IO (the cudaStreamCreate / cudaMalloc / cudaFree / cudaStreamDestroy / caches_.alloc / caches_.free / the forward
// pass / the settle_at / the running_state / the restored / the cells copy / the logits). Astra P1 lesson applied: the
// returned Blood value is USED not discarded (the consumer wiring uses the blood result when Ok; else stock). Precise
// CPU differential (stock parity + consumer dispatch + runtime OFF + typed status / success-only count + failure /
// overflow + valid / fallback cases incl invalid / overflow / multislot / long context). No .xltd use until Root SHA
// (the GLM pack is incomplete, geometry / source-only). No GPU0/1 / production / CUDA / BF16 / download / push /
// Source provenance comment omitted.
// stock formula; a missing DLL or a Blood error falls back to stock (safe).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf33 {

/// True when BLOOD_MF33_GLM5NEXT_SESSION_LIFECYCLE=1. Default off keeps the stock GLM5Next session host lifecycle.
bool blood_mf33_enabled();

/// The typed run status of the last mf33_glm5next_session_lifecycle call (M281 pattern): Ok on a clean Blood result;
/// DllFail / BloodErr / Truncated / Exc / Unsupported mean "fall back to stock". Unsupported (rc = 2) is the typed
/// fallback for a decision the Blood cannot make exactly -- it falls back to stock and, unlike Ok, is NOT counted as
/// success by call_count.
enum class Mf33Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported };
Mf33Status last_status();
uint64_t call_count();

/// session.cpp:260-266 max_window: wide_windows_asked ? (nextn > 0 && index_share_mtp ? 2 : 1) : 1 (--spec governs the
/// window; the tier of the block's own experts is not asked for here).
uint64_t blood_max_window(bool wide_windows_asked, int64_t nextn, bool index_share_mtp);

/// session.cpp:296-298 draft_begin guard: max_window < 2 || n < 1 -> 1 (return, no draft); else 0 (proceed).
uint64_t blood_draft_begin_guard(uint64_t max_window, int64_t n);

/// session.cpp:315-318 draft_end n: draft_ready ? min(max_n, 1) : 0 (one next-n block, one draft).
uint64_t blood_draft_end_n(bool draft_ready, int64_t max_n);

/// session.cpp:463-464 running_state pos validate: pos < 0 || pos > context || (save && pos > cells_valid) -> error
/// "glm5next: checkpoint exceeds valid cells" (ec 1); else ok (ec 0).
struct RunningStateValidateCheck { bool ok; int error_code; };
RunningStateValidateCheck blood_running_state_validate(int64_t pos, uint64_t context, bool save, uint64_t cells_valid);

/// session.cpp:482 running_restored pos validate: pos < 0 || pos > cells_valid -> error "glm5next: checkpoint exceeds
/// valid cells" (ec 1); else ok (ec 0).
RunningStateValidateCheck blood_running_restored_validate(int64_t pos, uint64_t cells_valid);

/// session.cpp:505-510 cells_bytes: lat = positions * kv_lora * 4; pool = (positions / max(1, kpool) + 1) * idx_dim * 4;
/// return n_mla * (lat + pool) + n_mla_draft * lat (the positional cells: the MLA latents + the indexer's pooled keys +
/// the drafter's latents; kCellFormat = 2 = fp32; sizeof(float) = 4).
uint64_t blood_cells_bytes(uint64_t positions, uint64_t kv_lora, uint64_t kpool, uint64_t idx_dim, uint64_t n_mla,
                           uint64_t n_mla_draft);

/// session.cpp:514-531 can_copy_cells_from validate: src null / src == this / &src->model_ != &model_ / device_ !=
/// src->device_ / positions < 0 / positions > context / positions > src->cells_valid_ / context_ != src->context_ /
/// n_seq_ != src->n_seq_ / shape mismatch -> false (0); else true (1).
uint64_t blood_can_copy_cells_validate(bool same_model, bool device_neq, bool positions_neg, bool positions_gt_context,
                                       bool positions_gt_src_valid, bool context_neq, bool n_seq_neq, bool shape_neq);

}  // namespace basalt::core::mf33
