#pragma once
// MF18: the ERNIE-5.5-Flash true continuation / prefill / decode host control in pure Blood
// (blood_m193.dll mf18_ernie55_decode_forward_prompt), consumed by the stock ernie55 session_decode.cpp
// (decode_window, draft_end, prefill_chunk), session_forward.cpp (forward_part) and session_prompt.cpp
// (make_prompt_bufs) under BLOOD_MF18_ERNIE55_DECODE_FORWARD_PROMPT=1. Blood is the decision-maker for the ERNIE-5.5
// session's continuation / prefill / decode host control -- the decode window's validate (the n_tokens out of range /
// the context limit reached), the draft_end's validate (the no dspark drafter loaded / the draft pending / the
// min(max_n, last_draft_n)), the prefill chunk's validate (the n_tokens <= 0 / the prefill exceeds context), the
// forward_part's rows (the T rows, the layers [l0, l1)), the prompt bufs alloc (the R * H * 4 + R * 4 bytes, the
// count_only granule rounding) and the decode window's chunks (the kMaxDecodeWindow granule, the last chunk's rows);
// C keeps the GPU kernel / launch and the OS IO (the cudaMalloc / cudaMemcpyAsync / cudaHostGetDevicePointer / the
// forward_part / the stage_rows / the join_moe / the sample_tokens / the tier->begin_token / the tier->publish_held /
// the tier->pump). This is the ERNIE-5.5 true continuation / prefill / decode host control (the ernie55 session,
// BEYOND MF15's session_state.cpp running_bytes / running_state / running_restored / cells_bytes / can_copy_cells_from
// / save_cells / trim_kv); MF15 did the ERNIE-5.5 session's state / continuation / checkpoint / KV restore, this is
// the ERNIE-5.5 session's own continuation / prefill / decode host control. The ERNIE-5.5 weights are SHA-verified
// Source provenance comment omitted.
// geometry-driven. Compile macro BLOOD_MF18_ERNIE55_DECODE_FORWARD_PROMPT ON + runtime env OFF keeps the full stock
// formula; a missing DLL or a Blood error falls back to stock (safe).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf18 {

/// True when BLOOD_MF18_ERNIE55_DECODE_FORWARD_PROMPT=1. Default off keeps the stock ernie55 continuation / prefill / decode host control.
bool blood_mf18_enabled();

/// The typed run status of the last mf18_ernie55_decode_forward_prompt call (M281 pattern): Ok on a clean Blood result;
/// DllFail / BloodErr / Truncated / Exc / Unsupported mean "fall back to stock". Unsupported (rc = 2) is the
/// typed fallback for a decision the Blood cannot make exactly -- it falls back to stock and, unlike Ok, is NOT
/// counted as success by call_count.
enum class Mf18Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported };
Mf18Status last_status();
uint64_t call_count();

/// decode_window (session_decode.cpp:40-158): the decode window's validate. ok / error_code (1 = n_tokens out of
/// range, 2 = context limit reached).
struct DecodeWindowCheck { bool ok; int error_code; };
DecodeWindowCheck blood_decode_window_validate(int64_t n_tokens, int64_t pos, int64_t context, int64_t kMaxDecodeWindow);

/// draft_end (session_decode.cpp:27-38): the draft_end's validate. ok / error_code (1 = no dspark drafter loaded),
/// n (min(max_n, last_draft_n), 0 if !draft_pending).
struct DraftEndCheck { bool ok; int error_code; int64_t n; };
DraftEndCheck blood_draft_end_validate(bool drafter_on, bool draft_pending, int64_t max_n, int64_t last_draft_n);

/// prefill_chunk (session_decode.cpp:160-248): the prefill chunk's validate. ok / error_code (1 = prefill exceeds
/// context; n_tokens <= 0 -> ok, n = 0).
struct PrefillChunkCheck { bool ok; int error_code; };
PrefillChunkCheck blood_prefill_chunk_validate(int64_t n_tokens, int64_t pos, int64_t context);

/// forward_part (session_forward.cpp:20-68): the forward_part's rows. rows = T, layers = l1 - l0, n_layers (the whole cut).
struct ForwardPartRowsCheck { int64_t rows; int64_t layers; int64_t n_layers; };
ForwardPartRowsCheck blood_forward_part_rows(int64_t T, int64_t l0, int64_t l1, int64_t n_layers);

/// make_prompt_bufs (session_prompt.cpp:92-123): the prompt bufs alloc. bytes = R * H * 4 + R * 4 (the x_in float
/// R*H*4 + the pos int32 R*4); count_only_bytes = (bytes + (alloc_granule - 1)) / alloc_granule * alloc_granule.
struct PromptBufsAllocCheck { uint64_t bytes; uint64_t count_only_bytes; };
PromptBufsAllocCheck blood_prompt_bufs_alloc(uint64_t R, uint64_t H, uint64_t alloc_granule);

/// decode_window chunks (session_decode.cpp:40-158): the decode window's chunks (the kMaxDecodeWindow granule, the
/// last chunk's rows). n_chunks / last_chunk_rows.
struct DecodeWindowChunksCheck { int64_t n_chunks; int64_t last_chunk_rows; };
DecodeWindowChunksCheck blood_decode_window_chunks(int64_t n_tokens, int64_t kMaxDecodeWindow);

}  // namespace basalt::core::mf18
