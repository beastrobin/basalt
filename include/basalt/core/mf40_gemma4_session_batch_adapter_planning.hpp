#pragma once
// MF40: the Gemma4 CPU host session/batch/adapter planning decisions in pure Blood (blood_m193.dll
// mf40_gemma4_session_batch_adapter_planning), consumed by the stock gemma4 session.cpp (lay_shared, lay_own, Session::init)
// + session_internal.hpp (max_window, prefill_window_rows) + adapter.cpp (shipped_profiles) under
// BLOOD_MF40_GEMMA4_SESSION_BATCH_ADAPTER_PLANNING=1. Blood is the decision-maker for the Gemma4 CPU host session/batch/
// adapter planning (BEYOND MF2's Gemma4 attention, MF23's session_decode / session_forward / session_prompt, MF27's session_
// decode draft_begin/draft_end + session_forward draft_chain (draft_chain_grid / draft_layer_qd), MF32's session_state.cpp
// running_bytes / cells_plan_validate + session.cpp logit_tap_bytes / pool_cells validate / seg cap / attach_bytes). The CPU
// host session/batch/adapter planning decisions (the lay_shared qmax/kmax, the lay_own lp/io + pick/lp bytes, the Session::
// init pinned staging bytes, the session_internal max_window / prefill_window_rows, the adapter shipped_profiles); C keeps
// the actual device launches / OS IO (the cudaMalloc / the cudaMallocHost / the cudaFree / the cudaStreamCreate / the
// cudaEventCreate / the pooled_.add_fixed / the pooled_.add_cells / the prompt.init / the Shared::init / the forward scratch /
// the drafter / the pinned staging). This is the Gemma4 session/batch/adapter planning lifecycle (BEYOND MF2 / MF23 / MF27 /
// MF32). Avoid Sol MF27 generic draft bridge (session_forward.cpp draft_chain_grid / draft_layer_qd) and corrected graph/IO
// (session_decode draft_begin_io_fill / draft_graph_dispatch, session_forward draft_chain embed/pick/lp/end/conf -- MF40
// modes are in session.cpp + session_internal.hpp + adapter.cpp, no overlap). Pure Blood output actually consumed (the blood
// result is used when Ok; else stock). Independent CPU comparison and legal varied stub, explicit stock fallback for each
// failed result, actual macro ON/OFF compile. Compile macro BLOOD_MF40_GEMMA4_SESSION_BATCH_ADAPTER_PLANNING ON + runtime env
// OFF keeps the full stock formula; a missing DLL or a Blood error falls back to stock (safe).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf40 {

/// True when BLOOD_MF40_GEMMA4_SESSION_BATCH_ADAPTER_PLANNING=1. Default off keeps the stock Gemma4 session/batch/adapter
/// planning.
bool blood_mf40_enabled();

/// The typed run status of the last mf40_gemma4_session_batch_adapter_planning call (M281 pattern): Ok on a clean Blood
/// result; DllFail / BloodErr / Truncated / Exc / Unsupported mean "fall back to stock". Unsupported (rc = 2) is the typed
/// fallback for a decision the Blood cannot make exactly -- it falls back to stock and, unlike Ok, is NOT counted as
/// success by call_count.
enum class Mf40Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported, Disabled, ThreadFail, Trap, InvalidOutput };
Mf40Status last_status();
uint64_t call_count();

/// session.cpp:19-53 lay_shared qmax: n_head * hd (the max over layers with uniform shape = the per-layer value).
uint64_t blood_lay_shared_qkmax(uint64_t n_head, uint64_t hd, uint64_t n_kv);
/// session.cpp:19-53 lay_shared kmax: n_kv * hd.
uint64_t blood_lay_shared_kmax(uint64_t n_head, uint64_t hd, uint64_t n_kv);

/// session.cpp:62-75 lay_own lp_bytes: kRows * kLogprobStride (kRows = 8192, kLogprobStride = 130).
uint64_t blood_lay_own_lp_bytes(uint64_t kRows, uint64_t kLogprobStride);
/// session.cpp:71 lay_own io_bytes: (2 + kRows + 1) * 4.
uint64_t blood_lay_own_io_bytes(uint64_t kRows, uint64_t kLogprobStride);

/// session.cpp:73 lay_own pick_bytes: 4 * 32 = 128.
uint64_t blood_lay_own_pick_bytes(uint64_t kRows, uint64_t n_vocab, uint64_t row_logprobs_scratch_floats_val, uint64_t kLogprobStride);
/// session.cpp:74 lay_own lp_scratch_bytes: (row_logprobs_scratch_floats(kRows, n_vocab) + kRows * kLogprobStride) * 4.
uint64_t blood_lay_own_lp_scratch_bytes(uint64_t kRows, uint64_t n_vocab, uint64_t row_logprobs_scratch_floats_val, uint64_t kLogprobStride);

/// session.cpp:289 Session::init io_h_: kStage * 2 * kBatchRows * 4 (kStage = 4, kBatchRows = 64).
uint64_t blood_session_init_io_h(uint64_t kStage, uint64_t kBatchRows, uint64_t kRows, uint64_t kLogprobStride);
/// session.cpp:287 Session::init pick_h_: 4 * 32 = 128.
uint64_t blood_session_init_pick_h(uint64_t kStage, uint64_t kBatchRows, uint64_t kRows, uint64_t kLogprobStride);
/// session.cpp:276 Session::init ds_.io_h: (2 + kRows + 1) * 4.
uint64_t blood_session_init_ds_io_h(uint64_t kStage, uint64_t kBatchRows, uint64_t kRows, uint64_t kLogprobStride);
/// session.cpp:278 Session::init ds_.lp_h: kRows * kLogprobStride * 4.
uint64_t blood_session_init_ds_lp_h(uint64_t kStage, uint64_t kBatchRows, uint64_t kRows, uint64_t kLogprobStride);

/// session_internal.hpp:160 max_window: drafter ? clamp(spec, 1, kRows) : 1 (clamp(spec, 1, kRows) = max(1, min(spec, kRows))).
uint64_t blood_max_window_validate(uint64_t drafter, int64_t spec, uint64_t kRows);

/// session_internal.hpp:195 prefill_window_rows: pooled_empty ? 0 : kChunk (kChunk = 4096).
uint64_t blood_prefill_window_rows_validate(uint64_t pooled_empty, uint64_t kChunk);

/// adapter.cpp:33-36 shipped_profiles: key == "gemma4-30x128" -> 1 (has profile); else 0 (the 26B A4B's routing order).
uint64_t blood_shipped_profiles_validate(uint64_t key_is_30x128);

}  // namespace basalt::core::mf40
