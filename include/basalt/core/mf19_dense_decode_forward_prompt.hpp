#pragma once
// MF19: the Qwen3.5 / Qwen3.8 dense true continuation / prefill / decode host control in pure Blood
// (blood_m193.dll mf19_dense_decode_forward_prompt), consumed by the stock dense session_prompt.cpp (prefill_chunk,
// encode_image) and session_decode.cpp (decode_window tree / chunks) under BLOOD_MF19_DENSE_DECODE_FORWARD_PROMPT=1.
// Blood is the decision-maker for the dense session's continuation / prefill / decode host control -- the prefill
// chunk's validate (the n_tokens == 0 / the prompt passes the context), the decode window's tree validate (the
// use_tree = has_tree && tree_accepted && T >= 2 && T <= h_dtree_n_nodes && tokens0_eq), the decode window's chunks
// (the kWindow granule, the last chunk's rows), the prompt's canonical chunk grid (the chunk ends at the next
// multiple of the chunk of the absolute position, or at the end of the read), the forward_chunk's rows (the n, the
// chunk offset, the pos3 size n * 3) and the encode_image's validate (the started without --vision / the n_rows); C
// keeps the GPU kernel / launch and the OS IO (the cudaEventRecord / cudaStreamWaitEvent / cudaStreamSynchronize /
// cudaMemcpyAsync / the forward_chunk / the forward_window / the split_read / the prompt_split_read / the
// vision::decode_image / the encode_patches). This is the Qwen3.5 / Qwen3.8 dense true continuation / prefill /
// decode host control (the dense session, BEYOND MF13's session_state.cpp running_state / running_restored /
// cells_plan + session_decode.cpp decode_window + session.cpp init_state + session_internal.hpp max_window); MF13 did
// the dense session's state / continuation / cache lifecycle, this is the dense session's own continuation / prefill /
// decode host control (the prefill chunk, the decode window's tree / chunks, the prompt's canonical chunk grid, the
// forward_chunk's rows, the encode_image). The Qwen3.8 packs are local (Qwen3.8-27B-QUASAR-NVFP4.basalt,
// Qwen3.8-FN-NVFP4-DQ8.basalt); the pack is read-only metadata (not loaded), the formulas are geometry-driven.
// Compile macro BLOOD_MF19_DENSE_DECODE_FORWARD_PROMPT ON + runtime env OFF keeps the full stock formula; a missing
// DLL or a Blood error falls back to stock (safe).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf19 {

/// True when BLOOD_MF19_DENSE_DECODE_FORWARD_PROMPT=1. Default off keeps the stock dense continuation / prefill / decode host control.
bool blood_mf19_enabled();

/// The typed run status of the last mf19_dense_decode_forward_prompt call (M281 pattern): Ok on a clean Blood result;
/// DllFail / BloodErr / Truncated / Exc / Unsupported mean "fall back to stock". Unsupported (rc = 2) is the
/// typed fallback for a decision the Blood cannot make exactly -- it falls back to stock and, unlike Ok, is NOT
/// counted as success by call_count.
enum class Mf19Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported };
Mf19Status last_status();
uint64_t call_count();

/// prefill_chunk (session_prompt.cpp:6-66): the prefill chunk's validate. ok / error_code (1 = the prompt passes the
/// context; n_tokens == 0 -> ok, n = 0).
struct PrefillChunkCheck { bool ok; int error_code; };
PrefillChunkCheck blood_prefill_chunk_validate(int64_t n_tokens, int64_t pos, int64_t max_context);

/// decode_window tree (session_decode.cpp:9-79): the decode window's tree validate. use_tree = has_tree &&
/// tree_accepted && T >= 2 && T <= h_dtree_n_nodes && tokens0_eq; n_tokens (the decode window's n_tokens).
struct DecodeWindowTreeCheck { bool use_tree; int64_t n_tokens; };
DecodeWindowTreeCheck blood_decode_window_tree_validate(int64_t n_tokens, bool has_tree, bool tree_accepted, int64_t T,
                                                        int64_t h_dtree_n_nodes, bool tokens0_eq);

/// decode_window chunks (session_decode.cpp:9-79): the decode window's chunks (the kWindow granule, the last chunk's
/// rows). n_chunks / last_chunk_rows.
struct DecodeWindowChunksCheck { int64_t n_chunks; int64_t last_chunk_rows; };
DecodeWindowChunksCheck blood_decode_window_chunks(int64_t n_tokens, int64_t kWindow);

/// prompt chunk grid (session_prompt.cpp:50-64): the prompt's canonical chunk grid (a chunk ends at the next multiple
/// of the chunk of the absolute position, or at the end of the read). n_chunks / last_chunk_rows / first_chunk_rows.
struct PromptChunkGridCheck { int64_t n_chunks; int64_t last_chunk_rows; int64_t first_chunk_rows; };
PromptChunkGridCheck blood_prompt_chunk_grid(int64_t n_tokens, int64_t pos, int64_t chunk);

/// forward_chunk rows (session_prompt.cpp:54-58): the forward_chunk's rows. rows = n (the first chunk's rows),
/// chunk_offset = chunk - pos % chunk, pos3_size = n * 3 (the pos3 array is n * 3 int32).
struct ForwardChunkRowsCheck { int64_t rows; int64_t chunk_offset; uint64_t pos3_size; };
ForwardChunkRowsCheck blood_forward_chunk_rows(int64_t n_tokens, int64_t pos, int64_t chunk);

/// encode_image (session_prompt.cpp:68-84): the encode_image's validate. ok / error_code (1 = started without
/// --vision), n_rows_out (= n_rows).
struct EncodeImageCheck { bool ok; int error_code; int64_t n_rows_out; };
EncodeImageCheck blood_encode_image_validate(bool encoder_on, int64_t n_rows, int64_t n_embd);

}  // namespace basalt::core::mf19
