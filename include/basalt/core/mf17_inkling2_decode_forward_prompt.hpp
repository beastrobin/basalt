#pragma once
// MF17: the Inkling-2-Mini true continuation / prefill / decode host control in pure Blood
// (blood_m193.dll mf17_inkling2_decode_forward_prompt), consumed by the stock inkling2 session_decode.cpp
// (decode_window), session_prompt.cpp (prefill_chunk) and session_forward.cpp (refresh_tally, run_layer) under
// BLOOD_MF17_INKLING2_DECODE_FORWARD_PROMPT=1. Blood is the decision-maker for the Inkling-2 session's continuation /
// prefill / decode host control -- the decode window's validate (the empty window / the window starts past valid
// cells / the stale rings / the window runs past the context), the prefill chunk's validate (the prompt starts past
// valid cells / the stale rings / the prompt runs past the context / a read beside the windows is one prompt-path
// piece of the grid), the expert tally refresh (the expert pairs, the dirty flag, the tally_h size), the layer
// visit's rows (the rows * E), the decode window's chunks (the kWindowRows granule, the last chunk's rows) and the
// lookups increment (the n * n_used * visits); C keeps the GPU kernel / launch and the OS IO (the cudaMalloc /
// cudaMemcpyAsync / cudaMemsetAsync / the layer visits / the forward / the settle / the rebalance / the loan / the
// draft). This is the Inkling-2 true continuation / prefill / decode host control (the inkling2 session, BEYOND
// MF16's session_state.cpp caches_usable / count_backed / drop_stale_read_ahead / ensure_positions / running_state /
// cells_bytes and MF10's session / layer-split / cache planning); MF16 did the Inkling-2 session's state / checkpoint /
// KV restore, MF10 did the session / layer-split / cache planning, this is the Inkling-2 session's own continuation /
// prefill / decode host control. The Inkling-2 weights are SHA-verified
// Source provenance comment omitted.
// are geometry-driven. Compile macro BLOOD_MF17_INKLING2_DECODE_FORWARD_PROMPT ON + runtime env OFF keeps the full
// stock formula; a missing DLL or a Blood error falls back to stock (safe).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf17 {

/// True when BLOOD_MF17_INKLING2_DECODE_FORWARD_PROMPT=1. Default off keeps the stock inkling2 continuation / prefill / decode host control.
bool blood_mf17_enabled();

/// The typed run status of the last mf17_inkling2_decode_forward_prompt call (M281 pattern): Ok on a clean Blood result;
/// DllFail / BloodErr / Truncated / Exc / Unsupported mean "fall back to stock". Unsupported (rc = 2) is the
/// typed fallback for a decision the Blood cannot make exactly -- it falls back to stock and, unlike Ok, is NOT
/// counted as success by call_count.
enum class Mf17Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported };
Mf17Status last_status();
uint64_t call_count();

/// decode_window (session_decode.cpp:6-50): the decode window's validate. ok / error_code (1 = an empty window, 2 =
/// the window starts past valid cells, 3 = stale, 4 = the window runs past the context).
struct DecodeWindowCheck { bool ok; int error_code; };
DecodeWindowCheck blood_decode_window_validate(int64_t n_tokens, int64_t pos, int64_t cells_valid, int64_t context,
                                               bool stale, bool pos_gt_0);

/// prefill_chunk (session_prompt.cpp:6-58): the prefill chunk's validate. ok / error_code (1 = the prompt starts past
/// valid cells, 2 = stale, 3 = the prompt runs past the context, 4 = a read beside the windows is one prompt-path
/// piece of the grid).
struct PrefillChunkCheck { bool ok; int error_code; };
PrefillChunkCheck blood_prefill_chunk_validate(int64_t pos, int64_t cells_valid, int64_t n_tokens, int64_t context,
                                               bool stale, bool pos_gt_0, bool beside, bool staged, bool piece_eq,
                                               bool grid);

/// refresh_tally (session_forward.cpp:30-46): the expert tally refresh. ok / n (the expert pairs).
struct RefreshTallyCheck { bool ok; uint64_t n; };
RefreshTallyCheck blood_refresh_tally_expert_pairs(uint64_t n_expert, bool tally_dirty, uint64_t tally_h_size);

/// run_layer (session_forward.cpp:52-75): the layer visit's rows. RE = rows * E.
uint64_t blood_run_layer_rows(uint64_t rows, uint64_t E);

/// decode_window chunks (session_decode.cpp:32-50): the decode window's chunks (the kWindowRows granule, the last
/// chunk's rows). n_chunks / last_chunk_rows.
struct DecodeWindowChunksCheck { int64_t n_chunks; int64_t last_chunk_rows; };
DecodeWindowChunksCheck blood_decode_window_chunks(int64_t n_tokens, int64_t kWindowRows);

/// lookups increment (session_decode.cpp:50): lookups = n * n_used * visits_size.
uint64_t blood_lookups_increment(uint64_t n, uint64_t n_used, uint64_t visits_size);

}  // namespace basalt::core::mf17
