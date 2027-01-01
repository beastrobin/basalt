#pragma once
// MF27: the Gemma4 draft planning in pure Blood (blood_m193.dll mf27_gemma4_draft_planning), consumed by the stock
// gemma4 session_decode.cpp draft_begin / draft_end + session_forward.cpp draft_chain under
// BLOOD_MF27_GEMMA4_DRAFT_PLANNING=1. Blood is the decision-maker for the Gemma4 draft planning -- the draft_begin
// clamp (!drafter -> NotImplemented "gemma4: the pack has no drafter"; n = min(n, kRows - 1); n < 1 || pos < 1 || pos -
// 1 < win_pos || pos - 1 >= win_pos + win_rows -> no state for the row before, return {}), the draft_begin io fill
// (io_h[0] = pos, io_h[1] = pos - 1, io_h[2] = anchor), the draft_chain grid (per step j: embed = io + 2 + j, pick = io
// + 3 + j, lp = lp + j * kLogprobStride), the draft_end read (!drafter -> NotImplemented; pending == 0 -> return; n =
// min(pending, max_n); ids[i] = io_h[3 + i]; conf[i] = exp(lp_h[i * kLogprobStride])), the draft_begin graph dispatch
// (graphs.find(n) -> launch; direct.insert(n) or nocapture.count(n) -> draft_chain direct; else capture_or_direct) and
// the draft layer q dim (qd = n_head * hd); C keeps the actual device launches (the cudaMemcpyAsync /
// cudaStreamSynchronize / embed_rows / dproduct / norm_pack / wg::gemm / attn_prep / attn_decode / add_norm / gelu_mul /
// ffn_end / rms_norm_rows / sample_tokens / row_logprobs / PdlScope / capture_or_direct / note_no_graph). This is the
// Gemma4 draft planning (the gemma4 draft, BEYOND MF23's session_decode decode_window / session_forward stage /
// launch_window / session_prompt prefill_chunk); MF23 did the Gemma4 decode_window / stage / launch_window /
// prefill_chunk, this is the Gemma4 draft planning. Focus coherent host path, don't duplicate MF2 (attention-window /
// layer-shape / VRAM-room / attention-plane planning) / MF4 (session lifecycle) / MF23 (decode_window / stage /
// launch_window / prefill_chunk). Geometry only -- the formulas are geometry-driven, not pack-driven; the Gemma4 pack
// Source provenance comment omitted.
// separate scope, real model test by Root. Compile macro BLOOD_MF27_GEMMA4_DRAFT_PLANNING ON + runtime env OFF keeps
// the full stock formula; a missing DLL or a Blood error falls back to stock (safe).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf27 {

/// True when BLOOD_MF27_GEMMA4_DRAFT_PLANNING=1. Default off keeps the stock Gemma4 draft planning.
bool blood_mf27_enabled();

/// The typed run status of the last mf27_gemma4_draft_planning call (M281 pattern): Ok on a clean Blood result;
/// DllFail / BloodErr / Truncated / Exc / Unsupported mean "fall back to stock". Unsupported (rc = 2) is the typed
/// fallback for a decision the Blood cannot make exactly -- it falls back to stock and, unlike Ok, is NOT counted as
/// success by call_count.
enum class Mf27Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported };
Mf27Status last_status();
uint64_t call_count();

/// draft_begin clamp (session_decode.cpp:235-237): !has_drafter -> error_code 1 NotImplemented "gemma4: the pack has no
/// drafter"; n = min(n, k_rows - 1); n < 1 || pos < 1 || pos - 1 < win_pos || pos - 1 >= win_pos + win_rows -> n_out = 0
/// (no state for the row before, return {}); else n_out = n.
struct DraftBeginClampCheck { uint64_t n_out; int error_code; };
DraftBeginClampCheck blood_draft_begin_clamp(bool has_drafter, int64_t n, int64_t k_rows, int64_t pos, int64_t win_pos,
                                             int64_t win_rows);

/// draft_begin io fill (session_decode.cpp:238-240): io_h[0] = pos; io_h[1] = pos - 1; io_h[2] = anchor (the anchor
/// slot, j == 2).
uint64_t blood_draft_begin_io_fill(int64_t pos, uint64_t anchor, uint64_t j);

/// draft_chain grid (session_forward.cpp:267,307,308): per step j: embed_off = 2 + j (ds_.io + 2 + j); pick_off = 3 + j
/// (ds_.io + 3 + j); lp_off = j * k_logprob_stride (ds_.lp + j * kLogprobStride).
struct DraftChainGridCheck { uint64_t embed_off; uint64_t pick_off; uint64_t lp_off; };
DraftChainGridCheck blood_draft_chain_grid(uint64_t j, uint64_t k_logprob_stride);

/// draft_end read (session_decode.cpp:270-276): !has_drafter -> error_code 1 NotImplemented "gemma4: the pack has no
/// drafter"; pending == 0 -> n_out = 0; n = min(pending, max_n); ids_off = 3 + i (ds_.io_h[3 + i]); conf_form = 0
/// (conf[i] = exp(ds_.lp_h[i * kLogprobStride]), a log probability exponentiated).
struct DraftEndReadCheck { uint64_t n_out; uint64_t ids_off; uint64_t conf_form; int error_code; };
DraftEndReadCheck blood_draft_end_read(bool has_drafter, int64_t pending, int64_t max_n, uint64_t k_logprob_stride,
                                       uint64_t i);

/// draft_begin graph dispatch (session_decode.cpp:246-257): has_graph -> route 0 (launch the captured graph);
/// !is_direct (the first observation inserts into direct) or is_nocapture -> route 1 (draft_chain direct);
/// otherwise route 2 (capture_or_direct). The consumer owns the insertion side effect.
uint64_t blood_draft_graph_dispatch(bool has_graph, bool is_direct, bool is_nocapture);

/// draft layer q dim (session_forward.cpp:270): qd = n_head * hd (the draft layer's q dim).
uint64_t blood_draft_layer_qd(uint64_t n_head, uint64_t hd);

// One result per element; a failed call never overwrites a valid stock value.
inline int32_t draft_begin_io_or_stock(bool enabled, int64_t pos, int32_t anchor, uint64_t j) {
    const int32_t stock = j == 0 ? (int32_t) pos : (j == 1 ? (int32_t) pos - 1 : anchor);
    if (!enabled) return stock;
    const uint64_t v = blood_draft_begin_io_fill(pos, (uint64_t) anchor, j);
    return last_status() == Mf27Status::Ok ? (int32_t) v : stock;
}

// Route 0 must have a real graph; route 1 is the first direct run or a known
// failed capture; route 2 is a capture retry after the first direct run.
// The direct set is updated independently, before launching/capturing as in stock.
inline uint64_t draft_graph_route_or_stock(bool enabled, bool has_graph, bool seen_direct, bool nocapture) {
    const uint64_t stock = has_graph ? 0u : (!seen_direct || nocapture ? 1u : 2u);
    if (!enabled) return stock;
    const auto route = blood_draft_graph_dispatch(has_graph, seen_direct, nocapture);
    if (last_status() != Mf27Status::Ok || route > 2 || (route == 0) != has_graph) return stock;
    // A fresh n must be warmed with the direct launch and a refused capture
    // must remain direct. Do not let a semantically inconsistent plan skip it.
    if (route != stock) return stock;
    return route;
}

}  // namespace basalt::core::mf27
