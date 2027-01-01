#pragma once
// MF23: the Gemma4 true continuation / prefill / decode host control in pure Blood
// (blood_m193.dll mf23_gemma4_decode_forward_prompt), consumed by the stock gemma4 session_decode.cpp
// (decode_window), session_forward.cpp (stage, launch_window, forward) and session_prompt.cpp (prefill_chunk) under
// BLOOD_MF23_GEMMA4_DECODE_FORWARD_PROMPT=1. Blood is the decision-maker for the Gemma4 session's true continuation /
// prefill / decode host control -- the decode window's validate ext (the empty window / the window starts past valid
// cells / the stale / the window runs past the context, beyond MF4's mode 6 decode_window_validate), the decode
// window's chunks (the kRows granule, the last chunk's rows), the decode window's head (the want = row_tokens ||
// (last && (next_token || logits)), the head = !want ? 0 : row_tokens ? n : 1), the forward's staging keys (the io
// bytes = 2 * R * 4, the lookups = rows * n_used * n_layers, the full layers' keys), the forward's graph key (the
// keys << 16 | head << 8 | rows), the prefill chunk's validate (the prompt starts past valid cells / the stale / the
// prompt runs past the context) and the prefill chunk's canonical grid (each ends at the next multiple of kChunk of
// the absolute position); C keeps the GPU kernel / launch and the OS IO (the cudaMemcpyAsync / cudaEventRecord /
// cudaStreamSynchronize / the forward / the stage / the graph / the body / the draw / the host_sync / the
// device_copy / the capture_or_direct / the experts' begin_window / end_window). This is the Gemma4 true continuation
// / prefill / decode host control (the gemma4 session, BEYOND MF4's session_lifecycle.hpp 7 modes + session_state.cpp);
// MF4 did the Gemma4 / Muse session lifecycle state machine, MF2 did the Gemma4 attention-window / layer-shape /
// VRAM-room / attention-plane planning, this is the Gemma4 session's own true continuation / prefill / decode host
// control (the decode window, the forward's staging / graph key, the prefill chunk, the prefill chunk's canonical
// grid). Model geometry only, no model read/load. The Gemma4 packs are local (Gemma-4-26B-A4B-it-NVFP4-F8.basalt,
// Gemma-4-31B-it-NVFP4-F8.basalt); the pack is read-only metadata (not loaded), the formulas are geometry-driven.
// Compile macro BLOOD_MF23_GEMMA4_DECODE_FORWARD_PROMPT ON + runtime env OFF keeps the full stock formula; a missing
// DLL or a Blood error falls back to stock (safe).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf23 {

/// True when BLOOD_MF23_GEMMA4_DECODE_FORWARD_PROMPT=1. Default off keeps the stock Gemma4 true continuation /
/// prefill / decode host control.
bool blood_mf23_enabled();

/// The typed run status of the last mf23_gemma4_decode_forward_prompt call (M281 pattern): Ok on a clean Blood result;
/// DllFail / BloodErr / Truncated / Exc / Unsupported mean "fall back to stock". Unsupported (rc = 2) is the
/// typed fallback for a decision the Blood cannot make exactly -- it falls back to stock and, unlike Ok, is NOT
/// counted as success by call_count.
enum class Mf23Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported };
Mf23Status last_status();
uint64_t call_count();

/// decode_window (session_decode.cpp:11-50): the decode window's validate ext. ok / error_code (1 = Error "gemma4: an
/// empty window", n_tokens < 1; 2 = Error "gemma4: the window starts past valid cells", pos < 0 || pos >
/// cells_valid; 3 = stale(), stale && pos > 0; 4 = Refused "gemma4: the window runs past the context", pos +
/// n_tokens > context).
struct DecodeWindowValidateExtCheck { bool ok; int error_code; };
DecodeWindowValidateExtCheck blood_decode_window_validate_ext(int64_t n_tokens, int64_t pos, int64_t cells_valid,
                                                              bool stale, int64_t context);

/// decode_window chunks (session_decode.cpp:11-50): the decode window's chunks (the kRows granule, the last chunk's
/// rows). n_chunks / last_chunk_rows.
struct DecodeWindowChunksCheck { int64_t n_chunks; int64_t last_chunk_rows; };
DecodeWindowChunksCheck blood_decode_window_chunks(int64_t n_tokens, int64_t kRows);

/// decode_window head (session_decode.cpp:11-50): the decode window's head. want = row_tokens || (last && (next_token
/// || logits)); head = !want ? 0 : row_tokens ? n_tokens : 1.
struct DecodeWindowHeadCheck { bool want; int64_t head; };
DecodeWindowHeadCheck blood_decode_window_head(int64_t n_tokens, bool row_tokens, bool last, bool next_token,
                                               bool logits);

/// forward stage keys (session_forward.cpp:21-63): the forward's staging keys. io_bytes = 2 * R * 4 (the stage's io
/// bytes, the tokens + positions); lookups = rows * n_used * n_layers (the expert lookups); keys = rows * n_used *
/// n_layers (the full layers' keys, the stage's return).
struct ForwardStageKeysCheck { uint64_t io_bytes; uint64_t lookups; uint64_t keys; };
ForwardStageKeysCheck blood_forward_stage_keys(uint64_t rows, uint64_t R, uint64_t n_used, uint64_t n_layers);

/// forward key (session_forward.cpp:48-63): the forward's graph key. key = (keys << 16) | (head << 8) | rows.
struct ForwardKeyCheck { uint64_t key; };
ForwardKeyCheck blood_forward_key(uint64_t keys, uint64_t head, uint64_t rows);

/// prefill_chunk (session_prompt.cpp:12-57): the prefill chunk's validate. ok / error_code (1 = Error "gemma4: the
/// prompt starts past valid cells", pos < 0 || pos > cells_valid || n_tokens < 0; 2 = stale(), stale && pos > 0; 3 =
/// Refused "gemma4: the prompt runs past the context", pos + n_tokens > context).
struct PrefillChunkValidateCheck { bool ok; int error_code; };
PrefillChunkValidateCheck blood_prefill_chunk_validate(int64_t n_tokens, int64_t pos, int64_t cells_valid, bool stale,
                                                        int64_t context);

/// prefill chunk grid (session_prompt.cpp:12-57): the prefill chunk's canonical grid (each ends at the next multiple
/// of kChunk of the absolute position). n_chunks / last_chunk_rows / first_chunk_rows.
struct PrefillChunkGridCheck { int64_t n_chunks; int64_t last_chunk_rows; int64_t first_chunk_rows; };
PrefillChunkGridCheck blood_prefill_chunk_grid(int64_t n_tokens, int64_t pos, int64_t kChunk);

}  // namespace basalt::core::mf23
