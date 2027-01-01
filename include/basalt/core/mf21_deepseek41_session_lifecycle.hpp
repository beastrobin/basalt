#pragma once
// MF21: the DeepSeek V4.1 actual session lifecycle in pure Blood
// (blood_m193.dll mf21_deepseek41_session_lifecycle), consumed by the stock deepseek41 session_state.cpp
// (running_state, running_restored, save_profile), session_decode.cpp (draft_begin, draft_batch) and
// session_prompt.cpp (prefill_chunk) under BLOOD_MF21_DEEPSEEK41_SESSION_LIFECYCLE=1. Blood is the decision-maker
// for the DeepSeek V4.1 session's lifecycle -- the running state's validate (the no state yet / the may_save
// kSkippedRows), the running state's restore validate (the no state yet / the cannot restore running state past
// valid KV cells), the draft begin's validate (the no drafter is loaded / the drafting requires a decode window of
// at least 2 / the cap), the draft batch's validate (the a draft batch of sessions of another model / the no drafter
// is loaded), the prefill chunk's validate (the can_resume kSkippedRows) and the save profile's validate (the lookups
// == saved_lookups_ no save / the incomplete layer coverage); C keeps the GPU kernel / launch and the OS IO (the
// cudaMalloc / cudaMemset / the forward / the KDA / the MLA / the indexer / the prompt_moe / the expert tier / the
// drafter / the dspark). This is the DeepSeek V4.1 actual session lifecycle (the deepseek41 session, BEYOND MF5b's
// loader pack geometry + MF6's GPU-mode split / layer-cache planning); MF5b did the DeepSeek V4.1 loader pack
// geometry (experts layout + Engram + router weight), MF6 did the DeepSeek V4 GPU-mode split / layer-cache planning,
// this is the DeepSeek V4.1 session's own lifecycle (the running state / restore, the draft begin / batch, the
// prefill chunk, the save profile). The DeepSeek V4.1 pack is local (DeepSeek-V4.1-Flash-1214-UD-IQ1_M.basalt,
// SHA-verified); the pack is read-only metadata (not loaded), the formulas are geometry-driven.
// Compile macro BLOOD_MF21_DEEPSEEK41_SESSION_LIFECYCLE ON + runtime env OFF keeps the full stock formula; a missing
// DLL or a Blood error falls back to stock (safe).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf21 {

/// True when BLOOD_MF21_DEEPSEEK41_SESSION_LIFECYCLE=1. Default off keeps the stock DeepSeek V4.1 session lifecycle.
bool blood_mf21_enabled();

/// The typed run status of the last mf21_deepseek41_session_lifecycle call (M281 pattern): Ok on a clean Blood result;
/// DllFail / BloodErr / Truncated / Exc / Unsupported mean "fall back to stock". Unsupported (rc = 2) is the
/// typed fallback for a decision the Blood cannot make exactly -- it falls back to stock and, unlike Ok, is NOT
/// counted as success by call_count.
enum class Mf21Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported };
Mf21Status last_status();
uint64_t call_count();

/// running_state (session_state.cpp:41-55): the running state's validate. ok / error_code (1 = NotImplemented "no
/// state yet"; 2 = Error kSkippedRows, the may_save pos < whole_from when save).
struct RunningStateCheck { bool ok; int error_code; };
RunningStateCheck blood_running_state_validate(bool ops_on, int64_t pos, bool save, int64_t whole_from);

/// running_restored (session_state.cpp:57-67): the running state's restore validate. ok / error_code (1 = Error "no
/// state yet"; 2 = Error "deepseek41: cannot restore running state past valid KV cells", pos < 0 || pos > kv_valid).
struct RunningRestoredCheck { bool ok; int error_code; };
RunningRestoredCheck blood_running_restored_validate(bool ops_on, int64_t pos, int64_t kv_valid);

/// draft_begin (session_decode.cpp:6-35): the draft begin's validate. ok / error_code (1 = NotImplemented "deepseek41:
/// no drafter is loaded"; 2 = Error "deepseek41: drafting requires a decode window of at least 2", cap < 1), cap (=
/// min(max_window - 1, kDsparkBlock)).
struct DraftBeginCheck { bool ok; int error_code; int64_t cap; };
DraftBeginCheck blood_draft_begin_validate(bool drafter_on, int64_t max_window, int64_t kDsparkBlock, int64_t n);

/// draft_batch (session_decode.cpp:39-70): the draft batch's validate. ok / error_code (1 = Error "deepseek41: a
/// draft batch of sessions of another model", same_model_count < count; 2 = NotImplemented "deepseek41: no drafter is
/// loaded", drafters_loaded_count < count; count <= 0 / count == 1 -> ok).
struct DraftBatchCheck { bool ok; int error_code; };
DraftBatchCheck blood_draft_batch_validate(int64_t count, int64_t same_model_count, int64_t drafters_loaded_count);

/// prefill_chunk (session_prompt.cpp:6-62): the prefill chunk's validate. ok / error_code (1 = Error kSkippedRows,
/// !can_resume(pos, pos + n_tokens + max(rows_after, 0)), the can_resume: pos >= 0 && end >= 0 && pos <= kv_valid &&
/// end <= context).
struct PrefillChunkCheck { bool ok; int error_code; };
PrefillChunkCheck blood_prefill_chunk_validate(int64_t pos, int64_t n_tokens, int64_t rows_after, int64_t kv_valid,
                                               int64_t context);

/// save_profile (session_state.cpp:17-38): the save profile's validate. ok / error_code (lookups == saved_lookups ->
/// ok, return no save; pairs_size != n_layers * n_expert -> error_code 1 warn "incomplete layer coverage"; else ok
/// write_expert_profile).
struct SaveProfileCheck { bool ok; int error_code; };
SaveProfileCheck blood_save_profile_validate(int64_t lookups, int64_t saved_lookups, int64_t n_layers,
                                             int64_t n_expert, int64_t pairs_size);

}  // namespace basalt::core::mf21
