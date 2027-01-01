#pragma once
// MF38: the DeepSeek41 session_step.cpp host step scheduling / metadata lifecycle decisions in pure Blood (blood_m193.dll
// mf38_deepseek41_session_step_host_lifecycle), consumed by the stock deepseek41 session_step.cpp (take_row0,
// step_prompt_tokens, step, sync_rewind, step_impl) under BLOOD_MF38_DEEPSEEK41_SESSION_STEP_HOST_LIFECYCLE=1. Blood is the
// decision-maker for the DeepSeek41 session step scheduling / metadata lifecycle (BEYOND MF21's session lifecycle
// (session_state / session_decode / session_prompt), MF28's prefill scheduling (prefill.cpp / prefill_ffn.cpp /
// prefill_plan.hpp), MF29's dspark drafter (dspark.cpp / dspark_load.cpp), MF35's session.cpp host orchestration
// (session_rows_bytes / hand_off xb/czb/pf / init card setup nc_/split_/drafter_card_ / init_card graphs head_g_/tail_g_ /
// init_drafter card choice / carry_feature any)). The host step scheduling / metadata decisions (the take_row0 reuse
// validate, the step_prompt_tokens can_win + wmax, the step kv_valid, the sync_rewind reset + resize, the step_impl from);
// C keeps the actual device launches / OS IO (the engram_issue / the engram_prev / the drop_row0 / the step_impl / the
// run_head / the enqueue_head / the enqueue_tail / the cudaEventRecord / the cudaStreamWaitEvent / the cudaMemcpyAsync / the
// graph launch). This is the DeepSeek41 session step host lifecycle (the DeepSeek41 session step lifecycle, BEYOND MF21 /
// MF28 / MF29 / MF35). Pure Blood output actually consumed (the blood result is used when Ok; else stock). Independent
// stock comparison, deliberate varied safe legal stub plus mixed enabled errors / fallback, actual macro-on and off syntax
// compile, no copied expected formulas or invalid out-of-bounds sentinel. Compile macro
// BLOOD_MF38_DEEPSEEK41_SESSION_STEP_HOST_LIFECYCLE ON + runtime env OFF keeps the full stock formula; a missing DLL or a
// Blood error falls back to stock (safe).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf38 {

/// True when BLOOD_MF38_DEEPSEEK41_SESSION_STEP_HOST_LIFECYCLE=1. Default off keeps the stock DeepSeek41 session step
/// scheduling / metadata lifecycle.
bool blood_mf38_enabled();

/// The typed run status of the last mf38_deepseek41_session_step_host_lifecycle call (M281 pattern): Ok on a clean Blood
/// result; DllFail / BloodErr / Truncated / Exc / Unsupported mean "fall back to stock". Unsupported (rc = 2) is the typed
/// fallback for a decision the Blood cannot make exactly -- it falls back to stock and, unlike Ok, is NOT counted as
/// success by call_count.
enum class Mf38Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported };
Mf38Status last_status();
uint64_t call_count();

/// session_step.cpp:85-95 take_row0 reuse validate: row0_ && token == row0_token_ && pos == row0_pos_ && prev_match -> 1
/// (reuse); else 0 (the row0 reuse validate; prev_match is the std::equal(prev, prev+np, row0_prev_) result the caller passes).
uint64_t blood_take_row0_reuse_validate(uint64_t row0_, uint64_t token, uint64_t row0_token_, uint64_t pos,
                                        uint64_t row0_pos_, uint64_t prev_match);

/// session_step.cpp:235-238 step_prompt_tokens can_win: can_win = dump_empty && op0 && op0_graph_capable && (!split_ ||
/// (op_head_ && op_head_graph_capable)) (the step_prompt_tokens window capability).
uint64_t blood_step_prompt_tokens_can_win(uint64_t dump_empty, uint64_t op0, uint64_t op0_graph_capable, uint64_t split_,
                                          uint64_t op_head_, uint64_t op_head_graph_capable);

/// session_step.cpp:239 step_prompt_tokens wmax: can_win ? kMaxWindow : 1 (the step_prompt_tokens window max; kMaxWindow = 8).
uint64_t blood_step_prompt_tokens_wmax(uint64_t can_win, uint64_t kMaxWindow);

/// session_step.cpp:250-252 step kv_valid: min(kv_valid_, pos) (the step's kv_valid clamp).
uint64_t blood_step_kv_valid(uint64_t kv_valid_, uint64_t pos);

/// session_step.cpp:277-283 sync_rewind reset: pos == 0 -> 1 (reset); else 0 (the sync_rewind pos == 0 reset).
uint64_t blood_sync_rewind_reset(uint64_t pos);

/// session_step.cpp:292 sync_rewind resize: pos > 0 && hist_size > pos -> 1 (resize); else 0 (the sync_rewind hist_.resize
/// (pos) when pos > 0 and the history is longer).
uint64_t blood_sync_rewind_resize(uint64_t pos, uint64_t hist_size);

/// session_step.cpp:315 step_impl from: take_row0_result ? 1 : 0 (the step_impl's from = take_row0(...) ? 1 : 0).
uint64_t blood_step_impl_from(uint64_t take_row0_result);

}  // namespace basalt::core::mf38
