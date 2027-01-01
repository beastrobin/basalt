#pragma once
// MF22: the MuseGlimmer true text continuation / prefill / decode host control in pure Blood
// (blood_m193.dll mf22_museglimmer_decode_forward_prompt), consumed by the stock museglimmer session_decode.cpp
// (decode_window), session_forward.cpp (stage, forward) and session_prompt.cpp (prefill_chunk) under
// BLOOD_MF22_MUSEGLIMMER_DECODE_FORWARD_PROMPT=1. Blood is the decision-maker for the MuseGlimmer session's true
// text continuation / prefill / decode host control -- the decode window's validate (the empty window / the stale /
// the window runs past the context), the decode window's chunks (the cap granule, the last chunk's rows), the decode
// window's head (the want = row_tokens || (last && (next_token || logits)), the head = !want ? 0 : row_tokens ? n : 1),
// the forward's staging rows (the io bytes = (adapted ? 3 : 2) * R * 4, the stage stride = kStage), the forward's graph
// key (the head << 8 | rows) and the prefill chunk's validate (the stale / the prompt runs past the context); C keeps
// the GPU kernel / launch and the OS IO (the cudaMemcpyAsync / cudaEventRecord / cudaStreamSynchronize / the forward /
// the stage / the graph / the split_window / the draft_commit / the draw / the host_sync / the tree_window). This is
// the MuseGlimmer true text continuation / prefill / decode host control (the museglimmer session, BEYOND MF14's
// session_state.cpp running_bytes / running_state / cells_bytes / reusable_prefix / kv_fits_after /
// disk_identity_extra); MF14 did the MuseGlimmer session's state / continuation / cache lifecycle, this is the
// MuseGlimmer session's own true text continuation / prefill / decode host control (the decode window, the forward's
// staging / graph key, the prefill chunk). Do not overlap CP video or tokenizer, don't change graphics / CUDA
// kernels. The MuseGlimmer pack is local (Muse-Glimmer-1.5-30B-NVFP4.basalt); the pack is read-only metadata (not
// Source provenance comment omitted.
// Compile macro BLOOD_MF22_MUSEGLIMMER_DECODE_FORWARD_PROMPT ON + runtime env OFF keeps the full stock formula; a
// missing DLL or a Blood error falls back to stock (safe).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf22 {

/// True when BLOOD_MF22_MUSEGLIMMER_DECODE_FORWARD_PROMPT=1. Default off keeps the stock MuseGlimmer true text
/// continuation / prefill / decode host control.
bool blood_mf22_enabled();

/// The typed run status of the last mf22_museglimmer_decode_forward_prompt call (M281 pattern): Ok on a clean Blood
/// result; DllFail / BloodErr / Truncated / Exc / Unsupported mean "fall back to stock". Unsupported (rc = 2) is the
/// typed fallback for a decision the Blood cannot make exactly -- it falls back to stock and, unlike Ok, is NOT
/// counted as success by call_count.
enum class Mf22Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported };
Mf22Status last_status();
uint64_t call_count();

/// decode_window (session_decode.cpp:7-40): the decode window's validate. ok / error_code (1 = Error "museglimmer: an
/// empty window", n_tokens < 1; 2 = stale(), stale && pos > 0; 3 = Refused "museglimmer: the window runs past the
/// context", pos + n_tokens > context).
struct DecodeWindowValidateCheck { bool ok; int error_code; };
DecodeWindowValidateCheck blood_decode_window_validate(int64_t n_tokens, int64_t pos, bool stale, int64_t context,
                                                        int64_t kv_valid);

/// decode_window chunks (session_decode.cpp:7-40): the decode window's chunks (the cap granule, the last chunk's
/// rows). n_chunks / last_chunk_rows.
struct DecodeWindowChunksCheck { int64_t n_chunks; int64_t last_chunk_rows; };
DecodeWindowChunksCheck blood_decode_window_chunks(int64_t n_tokens, int64_t cap);

/// decode_window head (session_decode.cpp:7-40): the decode window's head. want = row_tokens || (last && (next_token
/// || logits)); head = !want ? 0 : row_tokens ? n_tokens : 1.
struct DecodeWindowHeadCheck { bool want; int64_t head; };
DecodeWindowHeadCheck blood_decode_window_head(int64_t n_tokens, bool row_tokens, bool last, bool next_token,
                                               bool logits);

/// forward stage rows (session_forward.cpp:14-31): the forward's staging rows. io_bytes = (adapted ? 3 : 2) * R * 4
/// (the stage's io bytes, the tokens + positions + the adapter id); stage_stride = kStage (the stage slots).
struct ForwardStageRowsCheck { uint64_t io_bytes; uint64_t stage_stride; };
ForwardStageRowsCheck blood_forward_stage_rows(uint64_t rows, uint64_t R, bool adapted, uint64_t kStage);

/// forward key (session_forward.cpp:34-72): the forward's graph key. key = (adapted << 63) | (tree << 62) |
/// ((dma_prefix >> 14) << 40) | (head << 8) | rows (the forward's graph key, session_forward.cpp:43-44); dma_prefix.
struct ForwardKeyCheck { uint64_t key; uint64_t dma_prefix; };
ForwardKeyCheck blood_forward_key(uint64_t head, uint64_t rows, bool tree, uint64_t dma_prefix, bool adapted);

/// prefill_chunk (session_prompt.cpp:49-64): the prefill chunk's validate. ok / error_code (1 = stale(), stale && pos
/// > 0; 2 = Refused "museglimmer: the prompt runs past the context", pos + n_tokens > context).
struct PrefillChunkValidateCheck { bool ok; int error_code; };
PrefillChunkValidateCheck blood_prefill_chunk_validate(int64_t n_tokens, int64_t pos, bool stale, int64_t context);

}  // namespace basalt::core::mf22
