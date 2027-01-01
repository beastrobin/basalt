#pragma once
// MF39: the Mistral5 host session work_layout / batch scratch / prompt routing lifecycle decisions in pure Blood
// (blood_m193.dll mf39_mistral5_work_layout_batch_scratch_prompt_routing), consumed by the stock mistral5 session.cpp
// (lay_draft_own, fixed_bytes, batch_bytes) + prompt_routed.cpp (routed_pays, stage_of, take_open) under
// BLOOD_MF39_MISTRAL5_WORK_LAYOUT_BATCH_SCRATCH_PROMPT_ROUTING=1. Blood is the decision-maker for the Mistral5 host session
// work_layout / batch scratch / prompt routing lifecycle (BEYOND MF12's execution_host pass_plan (prompt.cpp), MF24's
// session_decode / session_forward / session_prompt / session_mtp, MF26's session_mtp draft chain (draft_rows / draft_batch /
// draft_chain / draft_ready / draft_begin / draft_end), MF31's prompt planning (prompt.cpp chunk / tail / reserve / pass rows
// + prompt_file_ring.cpp banks_in / open validate), MF36's session.cpp q8_bytes / proj_width / lp_floats / cell_bytes /
// slot_bytes / lay_own_h_last / lay_own_logits). The host session work_layout / batch scratch / prompt routing decisions (the
// lay_draft_own bytes, the fixed_bytes total, the batch_logits bytes, the batch_graphs margin, the routed_pays validate, the
// stage_of, the take_open pass + routed); C keeps the actual device launches / OS IO (the lay_work / the cudaMalloc / the
// cudaHostAlloc / the cudaEventCreate / the routed reads / the ExpertTier / the prompt path / the batch windows / the graphs).
// This is the Mistral5 session work_layout / batch scratch / prompt routing lifecycle (BEYOND MF12 / MF24 / MF26 / MF31 / MF36).
// Pure Blood output actually consumed (the blood result is used when Ok; else stock). Independent stock comparison,
// deliberate varied safe legal stub plus mixed enabled errors / fallback, actual macro-on and off syntax compile, no copied
// expected formulas or invalid out-of-bounds sentinel. Avoid Sol MF26/27 corrected code (session_mtp.cpp draft_rows_grid /
// draft_batch / draft_io_fill + session_forward.cpp / session_decode.cpp MF27 -- MF39 modes are in session.cpp +
// prompt_routed.cpp, no overlap). Compile macro BLOOD_MF39_MISTRAL5_WORK_LAYOUT_BATCH_SCRATCH_PROMPT_ROUTING ON + runtime env
// OFF keeps the full stock formula; a missing DLL or a Blood error falls back to stock (safe).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf39 {

/// True when BLOOD_MF39_MISTRAL5_WORK_LAYOUT_BATCH_SCRATCH_PROMPT_ROUTING=1. Default off keeps the stock Mistral5 session
/// work_layout / batch scratch / prompt routing lifecycle.
bool blood_mf39_enabled();

/// The typed run status of the last mf39_mistral5_work_layout_batch_scratch_prompt_routing call (M281 pattern): Ok on a clean
/// Blood result; DllFail / BloodErr / Truncated / Exc / Unsupported mean "fall back to stock". Unsupported (rc = 2) is the
/// typed fallback for a decision the Blood cannot make exactly -- it falls back to stock and, unlike Ok, is NOT counted as
/// success by call_count.
enum class Mf39Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported, Disabled, ThreadFail, Trap, InvalidOutput };
Mf39Status last_status();
uint64_t call_count();

/// session.cpp:228-231 lay_draft_own lp_bytes: kMaxDrafts * kLogprobStride * 4 (the MTP chain's own scratch: the picks' log
/// probabilities; kMaxDrafts = 3, kLogprobStride = 130).
uint64_t blood_lay_draft_own_lp_bytes(uint64_t kMaxDrafts, uint64_t kLogprobStride);

/// session.cpp:228-231 lay_draft_own io_bytes: (2 * kMaxDrafts + 1) * 4 (the chain's positions and tokens).
uint64_t blood_lay_draft_own_io_bytes(uint64_t kMaxDrafts, uint64_t kLogprobStride);

/// session.cpp:233-242 fixed_bytes_total: lay_own_bytes + (mtp ? lay_draft_own_bytes_val : 0) (the session's fixed region
/// bytes: lay_own + if mtp lay_draft_own).
uint64_t blood_fixed_bytes_total(uint64_t lay_own_bytes, uint64_t mtp, uint64_t lay_draft_own_bytes_val);

/// session.cpp:343 batch_logits_bytes: rows * n_vocab * 4 (the batch's logits bytes).
uint64_t blood_batch_logits_bytes(uint64_t rows, uint64_t n_vocab);

/// session.cpp:348 batch_graphs_margin: rows_positive ? 256 << 20 : 0 (the batch windows' graphs margin: rows > 0 ? 256 MiB : 0).
uint64_t blood_batch_graphs_margin(uint64_t rows_positive);

/// prompt_routed.cpp:159-162 routed_pays_validate: rows >= 1 && rows <= kMaxChunk && acts_ && routed_fits -> 1 (proceed); else
/// 0 (false) (the prompt routing routed_pays validate; kMaxChunk = 16384).
uint64_t blood_routed_pays_validate(uint64_t rows, uint64_t kMaxChunk, uint64_t acts_, uint64_t routed_fits);

/// prompt_routed.cpp:139 stage_of_routed: routed_ ? min(off, kRoutedStage) : off (the prompt routing stage_of; kRoutedStage = 128).
uint64_t blood_stage_of_routed(uint64_t off, uint64_t kRoutedStage, uint64_t routed_);

/// prompt_routed.cpp:236-244 take_open_pass_routed: pass = !staging_ || (!small_ && (boundary_ >= 0 || pass_serves_val));
/// routed = staging_ && chunk_by_chunk_val && routed_pays_val; if (!routed && !pass) return 0; else return 1 (the prompt
/// routing take_open).
uint64_t blood_take_open_pass_routed(uint64_t staging_, uint64_t small_, int64_t boundary_, uint64_t pass_serves_val,
                                     uint64_t chunk_by_chunk_val, uint64_t routed_pays_val);

}  // namespace basalt::core::mf39
