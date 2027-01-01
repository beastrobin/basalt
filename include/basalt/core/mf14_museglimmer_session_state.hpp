#pragma once
// MF14: the Muse Glimmer session state / continuation / cache lifecycle in pure Blood (blood_m193.dll
// mf14_museglimmer_session_state), consumed by the stock museglimmer session_state.cpp (running_bytes /
// running_state ring checkpoint / disk_identity_extra / cells_bytes / reusable_prefix / kv_fits_after) under
// BLOOD_MF14_MUSEGLIMMER_SESSION_STATE=1. Blood is the decision-maker for the Muse Glimmer session's state /
// continuation / cache lifecycle -- the rings' checkpoints (the running bytes: a card's rings in one range, the first
// sliding-window layer per card), the running state's ring checkpoint (the rings as they lie: cells pos - window ..
// pos - 1 in ring order, a run to the ring's end then its start; the ring maps only the positions held), the disk
// identity extra ("rings cut" + the cut's begin per later card), the global layers' cells bytes (2 * positions *
// cell_bytes per non-swa layer), the reusable prefix (the conditions for reusing a parked conversation's cells) and
// the KV pool's fits-after (the per-card need vs the pool's free and the freed slot's held); C keeps the GPU kernel /
// launch and the OS IO. This is the Muse Glimmer session state / continuation / cache lifecycle (the museglimmer
// session, NOT the MF4 shared Gemma/Muse session lifecycle's 7 modes -- checkpoint_validate / ring_checkpoint wrap /
// restore_reset / cells_copy_plan / cell_bytes / cell_format / decode_window_validate); MF4 did the shared Gemma/Muse
// session lifecycle, this is the Muse Glimmer's own session state / continuation / cache lifecycle. Compile macro
// BLOOD_MF14_MUSEGLIMMER_SESSION_STATE ON + runtime env OFF keeps the full stock formula; a missing DLL or a Blood
// error falls back to stock (safe).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf14 {

/// True when BLOOD_MF14_MUSEGLIMMER_SESSION_STATE=1. Default off keeps the stock museglimmer session state / continuation / cache lifecycle.
bool blood_mf14_enabled();

/// The typed run status of the last mf14_museglimmer_session_state call (M281 pattern): Ok on a clean Blood result;
/// DllFail / BloodErr / Truncated / Exc / Unsupported mean "fall back to stock". Unsupported (rc = 2) is the
/// typed fallback for a decision the Blood cannot make exactly -- it falls back to stock and, unlike Ok, is NOT
/// counted as success by call_count.
enum class Mf14Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported };
Mf14Status last_status();
uint64_t call_count();

/// running_bytes (session_state.cpp:7-16): the rings' checkpoints. running_bytes = n_cards * window * caches_cs (the
/// first sliding-window layer per card).
uint64_t blood_running_bytes(uint64_t window, uint64_t caches_cs, uint64_t n_cards);

/// running_state ring checkpoint (session_state.cpp:26-72): the rings as they lie. ok / error_code (1 = the rings have
/// moved on more than kChunk positions past the checkpoint, 2 = a checkpoint past the session's position), first / run
/// / w_minus_run (the ring's two runs), regions_bytes (pos * cs if pos < window, else run * cs + (w - run) * cs).
struct RingCheckpointCheck { bool ok; int error_code; int64_t first; int64_t run; int64_t w_minus_run; uint64_t regions_bytes; };
RingCheckpointCheck blood_running_state_ring_checkpoint(int64_t pos, int64_t window, int64_t cap, uint64_t cs,
                                                         int64_t hist_size, int64_t kChunk, bool save);

/// disk_identity_extra (session_state.cpp:20-24): "rings cut" + for c=1..n_cards-1 " " + cut.begin(c). The Blood mode
/// passes the cut begins through; the bridge constructs the string.
std::string blood_disk_identity_extra(uint64_t n_cards, uint64_t cut_begin_1, uint64_t cut_begin_2, uint64_t cut_begin_3);

/// cells_bytes (session_state.cpp:85-90): the global layers' cells. cells_bytes = (n_layers - n_swa) * 2 * positions
/// * cell_bytes.
uint64_t blood_cells_bytes(uint64_t positions, uint64_t cell_bytes, uint64_t n_layers, uint64_t n_swa);

/// reusable_prefix (session_state.cpp:93-110): the conditions for reusing a parked conversation's cells. 0 if
/// positions <= 0 || positions > context || restored_tokens <= 0 || unchanged_tokens <= 0 || unchanged_tokens >
/// captured_tokens || captured_tokens > context || n_stages > 0 || !has_kv || !restored_image_match; else min(positions,
/// restored_tokens, unchanged_tokens).
int64_t blood_reusable_prefix(int64_t positions, int64_t context, int64_t restored_tokens, int64_t unchanged_tokens,
                              int64_t captured_tokens, uint64_t n_stages, bool has_kv, bool restored_image_match);

/// kv_fits_after (session_state.cpp:294-308): the per-card need vs the pool's free and the freed slot's held. want =
/// min(positions, context); need = want > backed ? growth : 0; fits = need <= pool_free + pool_held.
struct KvFitsAfterCheck { int64_t want; uint64_t need; bool fits; };
KvFitsAfterCheck blood_kv_fits_after(int64_t positions, int64_t context, int64_t backed, uint64_t growth,
                                     uint64_t pool_free, uint64_t pool_held);

}  // namespace basalt::core::mf14
