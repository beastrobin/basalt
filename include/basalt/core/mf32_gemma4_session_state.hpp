#pragma once
// MF32: the Gemma4 remaining actual session host state decisions in pure Blood (blood_m193.dll mf32_gemma4_session_state),
// consumed by the stock gemma4 session_state.cpp running_bytes / cells_plan validate + session.cpp Session::init segment
// caches cap / logit_tap_bytes / pool_cells validate / attach_bytes under BLOOD_MF32_GEMMA4_SESSION_STATE=1. Blood is the
// decision-maker for the Gemma4 remaining actual session host state decisions -- the running bytes (per layer: cs != 0 ->
// window * cs; else 2 * window * cell_bytes), the session init segment caches cap (cap = window > 0 ? window + kChunk :
// context), the session init logit / tap bytes (logit_bytes = kRows * n_vocab * 4; tap_bytes = drafter ? kRows * n_embd *
// 4 : 0), the pool cells validate (full not empty && full_cs == 0 -> fail; ring not empty && ring_cs == 0 -> fail), the
// attach bytes (shared + prompt + drafter) and the cells plan validate (&from == this || &from.m_ != &m_ || caches_.size()
// != from.caches_.size() || !pooled_.usable() || !from.pooled_.usable() -> false; else true); C keeps the actual device
// launches / OS IO (the cudaMalloc / cudaMemcpy / cudaEventRecord / cudaStreamWaitEvent / the pool cells / the segment
// caches / the shared scratch / the own buffers / the prompt path / the drafter / the logits / the taps). This is the
// Gemma4 remaining actual session host state decisions (the gemma4 session, BEYOND MF4's session_lifecycle.hpp
// mf4_checkpoint_validate / mf4_ring_checkpoint / mf4_restore_reset / mf4_cells_copy_plan / mf4_cell_bytes +
// session_state.cpp running_state / running_restored / cells_plan / cell_bytes / save_cells / restore_cells, MF23's
// session_decode / session_forward / session_prompt, MF27's draft planning). Focus coherent source-backed pure Blood CPU
// stock differential and actual consumed output not decorative flags; typed status/fallback, invalid/overflow/multislot.
// Don't duplicate MF4 / MF23 / MF27. The Gemma4 pack (Gemma-4-26B-A4B-it-NVFP4-F8, local) is read-only metadata (not
// Source provenance comment omitted.
// BLOOD_MF32_GEMMA4_SESSION_STATE ON + runtime env OFF keeps the full stock formula; a missing DLL or a Blood error falls
// back to stock (safe).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf32 {

/// True when BLOOD_MF32_GEMMA4_SESSION_STATE=1. Default off keeps the stock Gemma4 remaining actual session host state
/// decisions.
bool blood_mf32_enabled();

/// The typed run status of the last mf32_gemma4_session_state call (M281 pattern): Ok on a clean Blood result; DllFail /
/// BloodErr / Truncated / Exc / Unsupported mean "fall back to stock". Unsupported (rc = 2) is the typed fallback for a
/// decision the Blood cannot make exactly -- it falls back to stock and, unlike Ok, is NOT counted as success by
/// call_count.
enum class Mf32Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported };
Mf32Status last_status();
uint64_t call_count();

/// session_state.cpp:8-17 running_bytes (per layer): cs != 0 -> window * cs; else 2 * window * cell_bytes (the per-layer
/// running bytes: a ring layer's cells in one range, a full layer's K and V cells).
uint64_t blood_running_bytes_one(uint64_t window, uint64_t cs, uint64_t cell_bytes);

/// session.cpp:202 Session::init segment caches cap: cap = window > 0 ? window + kChunk : context (kChunk = 4096).
uint64_t blood_session_init_seg_cap(int64_t window, uint64_t k_chunk, uint64_t context);

/// session.cpp:178 Session::init logit / tap bytes: logit_bytes = kRows * n_vocab * 4; tap_bytes = drafter ? kRows *
/// n_embd * 4 : 0 (kRows = 8192).
struct SessionInitLogitTapBytesCheck { uint64_t logit_bytes; uint64_t tap_bytes; };
SessionInitLogitTapBytesCheck blood_session_init_logit_tap_bytes(uint64_t k_rows, uint64_t n_vocab, uint64_t n_embd,
                                                                 bool drafter);

/// session.cpp:191-192 pool cells validate: full not empty && full_cs == 0 -> fail (ec 1); ring not empty && ring_cs == 0
/// -> fail (ec 2); else ok (ec 0).
struct PoolCellsValidateCheck { bool ok; int error_code; };
PoolCellsValidateCheck blood_pool_cells_validate(bool full_not_empty, uint64_t full_cs, bool ring_not_empty,
                                                 uint64_t ring_cs);

/// session.cpp:78-110 attach bytes: shared + prompt + drafter (the attach bytes).
uint64_t blood_attach_bytes_one(uint64_t shared_bytes, uint64_t prompt_bytes, uint64_t drafter_bytes);

/// session_state.cpp:74-75 cells plan validate: &from == this || &from.m_ != &m_ || caches_.size() != from.caches_.size()
/// || !pooled_.usable() || !from.pooled_.usable() -> false (0); else true (1).
uint64_t blood_cells_plan_validate(bool same, bool caches_neq, bool pooled_not_usable, bool from_pooled_not_usable);

}  // namespace basalt::core::mf32
