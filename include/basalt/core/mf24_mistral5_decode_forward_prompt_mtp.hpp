#pragma once
// MF24: the Mistral5 actual continuation / prefill / decode / session_mtp host control in pure Blood
// (blood_m193.dll mf24_mistral5_decode_forward_prompt_mtp), consumed by the stock mistral5 session_decode.cpp
// (decode_window), session_forward.cpp (stage, forward), session_prompt.cpp (prefill_step) and session_mtp.cpp
// (mtp_history) under BLOOD_MF24_MISTRAL5_DECODE_FORWARD_PROMPT_MTP=1. Blood is the decision-maker for the Mistral5
// session's actual continuation / prefill / decode / session_mtp host control -- the decode window's validate (the
// empty window / the stale / the window runs past the context), the decode window's chunks (the w_.R granule, the
// last chunk's rows), the decode window's head (the want = row_tokens || (last && (next_token || logits)), the head =
// !want ? 0 : row_tokens ? n : 1), the forward's staging keys (the io bytes = (adapted ? 3 : 2) * w.R * 4, the stage
// stride = kStage), the forward's graph key (the single_window_graph_key: the adapted / all_on_card / vhead bits + the
// keys << 16 | head << 8 | rows), the prefill step's tail (rows <= chunk_from -> tail, rows_used = min(kRows, rows))
// and the MTP history's chunks (the w_.R granule, the last chunk's rows); C keeps the GPU kernel / launch and the OS IO
// (the cudaMemcpyAsync / cudaEventRecord / cudaStreamSynchronize / the forward / the stage / the graph / the body / the
// draw / the host_sync / the device_copy / the PdlScope / the embed_rows / the mtp_concat / the rms_norm_rows / the
// sdsa_keys / the replicate_streams / the single_window_graph_key / the begin_window / the launch_peers). This is the
// Mistral5 actual continuation / prefill / decode / session_mtp host control (the mistral5 session, BEYOND MF12's
// pass_plan.hpp 6 functions); MF12 did the Mistral5 per-model execution host (pass_plan.hpp), MF1 did the Mistral5
// pack geometry + slot lifecycle, this is the Mistral5 session's own actual continuation / prefill / decode /
// session_mtp host control (the decode window, the forward's staging / graph key, the prefill step's tail, the MTP
// history's chunks). The Mistral5 pack is local (Mistral-5-Nano-Preview-MXFP4.basalt); the pack is read-only metadata
// (not loaded), the formulas are geometry-driven. Preserve mixed stock/CUDA device path. No GPU0/1, production
// Source provenance comment omitted.
// ON + runtime env OFF keeps the full stock formula; a missing DLL or a Blood error falls back to stock (safe).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf24 {

/// True when BLOOD_MF24_MISTRAL5_DECODE_FORWARD_PROMPT_MTP=1. Default off keeps the stock Mistral5 actual
/// continuation / prefill / decode / session_mtp host control.
bool blood_mf24_enabled();

/// The typed run status of the last mf24_mistral5_decode_forward_prompt_mtp call (M281 pattern): Ok on a clean Blood
/// result; DllFail / BloodErr / Truncated / Exc / Unsupported mean "fall back to stock". Unsupported (rc = 2) is the
/// typed fallback for a decision the Blood cannot make exactly -- it falls back to stock and, unlike Ok, is NOT
/// counted as success by call_count.
enum class Mf24Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported };
Mf24Status last_status();
uint64_t call_count();

/// decode_window (session_decode.cpp:30-67): the decode window's validate. ok / error_code (1 = Error "mistral5: an
/// empty window", n_tokens < 1; 2 = stale(), stale && pos > 0; 3 = Refused "mistral5: the window runs past the
/// context", pos + n_tokens > context).
struct DecodeWindowValidateCheck { bool ok; int error_code; };
DecodeWindowValidateCheck blood_decode_window_validate(int64_t n_tokens, int64_t pos, bool stale, int64_t context,
                                                        int64_t cells_valid);

/// decode_window chunks (session_decode.cpp:30-67): the decode window's chunks (the w_.R granule, the last chunk's
/// rows). n_chunks / last_chunk_rows.
struct DecodeWindowChunksCheck { int64_t n_chunks; int64_t last_chunk_rows; };
DecodeWindowChunksCheck blood_decode_window_chunks(int64_t n_tokens, int64_t w_R);

/// decode_window head (session_decode.cpp:30-67): the decode window's head. want = row_tokens || (last && (next_token
/// || logits)); head = !want ? 0 : row_tokens ? n_tokens : 1.
struct DecodeWindowHeadCheck { bool want; int64_t head; };
DecodeWindowHeadCheck blood_decode_window_head(int64_t n_tokens, bool row_tokens, bool last, bool next_token,
                                               bool logits);

/// forward stage keys (session_forward.cpp:28-40): the forward's staging keys. io_bytes = (adapted ? 3 : 2) * w.R * 4
/// (the stage's io bytes, the tokens + positions + the adapter id); stage_stride = kStage (the stage slots).
struct ForwardStageKeysCheck { uint64_t io_bytes; uint64_t stage_stride; };
ForwardStageKeysCheck blood_forward_stage_keys(uint64_t rows, uint64_t R, bool adapted, uint64_t kStage);

/// forward key (session_forward.cpp:53-67): the forward's graph key. key = (adapted << 63) | (all_on_card << 62) |
/// (vhead << 61) | (keys << 16) | (head << 8) | rows (the single_window_graph_key).
struct ForwardKeyCheck { uint64_t key; };
ForwardKeyCheck blood_forward_key(uint64_t keys, bool all_on_card, uint64_t head, uint64_t rows, bool vhead,
                                  bool adapted);

/// prefill step tail (session_prompt.cpp:38-61): the prefill step's tail. tail = rows <= chunk_from (a window-sized
/// tail uses the window kernels); rows_used = min(kRows, rows).
struct PrefillStepTailCheck { bool tail; int64_t rows_used; };
PrefillStepTailCheck blood_prefill_step_tail(int64_t rows, int64_t kRows, int64_t chunk_from);

/// MTP history chunks (session_mtp.cpp:27-43): the MTP block's caches over the conversation's rows (each position's
/// entry reads the next token's embedding and the model's final state there), the w_.R granule. n_chunks /
/// last_chunk_rows.
struct MtpHistoryChunksCheck { int64_t n_chunks; int64_t last_chunk_rows; };
MtpHistoryChunksCheck blood_mtp_history_chunks(int64_t rows, int64_t w_R);

}  // namespace basalt::core::mf24
