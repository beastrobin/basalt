#pragma once
// MF26: the Mistral5 session_mtp.cpp draft chain host sequencing in pure Blood (blood_m193.dll
// mf26_mistral5_draft_chain), consumed by the stock session_mtp.cpp draft_batch fallback route, draft_most_keys,
// draft_io_fill, draft_rows_grid, draft_ready clamp, draft_begin keys + graph key, draft_end read under
// BLOOD_MF26_MISTRAL5_DRAFT_CHAIN=1. Blood is the decision-maker for the Mistral5 session_mtp.cpp draft chain host
// sequencing -- the draft_batch fallback route (count <= 1 || !m_.mtp() || batch_rows < count -> the stock base
// draft_batch), the draft_most_keys (keys_of(pos + most - 2), most_keys starts at 1), the draft_io_fill (io_h[j] = pos
// - 1 + j for j < kMaxDrafts, io_h[kMaxDrafts] = anchor), the draft_rows_grid (per step j: tok = io + (kMaxDrafts + j)
// * S, pick = io + (kMaxDrafts + 1 + j) * S, lp = lp + j * S * kLogprobStride for draft_rows; tok = io + kMaxDrafts +
// j, lp = lp + j * kLogprobStride for draft_chain's single slot), the draft_ready clamp (n = min(n, drafts,
// kMaxDrafts); n < 1 || pos < 1 || pos + n > context || !ensured -> n = 0; stale || !settle || mtp_next != pos - 1 -> n
// = 0), the draft_begin keys (keys_of(pos + n - 2)) + graph key ((keys << 10) | (steps << 2) | (off_card << 1) | ram)
// and the draft_end read (n = min(pending, max_n); ids[i] = io_h[kMaxDrafts + 1 + i]; conf = draft_map ? v : exp(v));
// C keeps the actual device launches (the embed_rows / mtp_concat / mx8 / rms_norm_rows / sdsa / add_rms_norm /
// window_mlp / moe / moe_route / moe_start / moe_finish / sample_tokens / sample_greedy_top_prob / row_top_prob /
// row_logprobs / map_ids / native_quantize_q8_1 / mx_screen_top1 / cudaMemcpyAsync / cudaMemcpy2DAsync /
// cudaStreamSynchronize / cudaEventRecord / cudaStreamWaitEvent / PdlScope / capture_or_direct / draft_ctx /
// begin_window / stage_row_kv / history_queue / history_flush / keys_of / ensured / settle / prompt_end /
// draft_graph_key). This is the Mistral5 session_mtp.cpp draft chain host sequencing (the mistral5 session_mtp, BEYOND
// MF24's mtp_history mode 6); MF24 did the Mistral5 session_mtp.cpp mtp_history chunks, this is the Mistral5
// session_mtp.cpp draft chain host sequencing. Focus coherent host path, don't duplicate MF1 (pack geometry + slot
// lifecycle) / MF12 (pass_plan.hpp execution host) / MF24 (decode/forward/prompt/mtp_history). Geometry only -- the
// formulas are geometry-driven, not pack-driven; the Mistral5 pack (Mistral-5-Nano-Preview-MXFP4) is read-only metadata
// (not loaded). Actual device launches stay CUDA C. No GPU0/1, production 8085/8185, CUDA modifications, model
// Source provenance comment omitted.
// the full stock formula; a missing DLL or a Blood error falls back to stock (safe).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf26 {

/// True when BLOOD_MF26_MISTRAL5_DRAFT_CHAIN=1. Default off keeps the stock Mistral5 session_mtp.cpp draft chain host
/// sequencing.
bool blood_mf26_enabled();

/// The typed run status of the last mf26_mistral5_draft_chain call (M281 pattern): Ok on a clean Blood result;
/// DllFail / BloodErr / Truncated / Exc / Unsupported mean "fall back to stock". Unsupported (rc = 2) is the typed
/// fallback for a decision the Blood cannot make exactly -- it falls back to stock and, unlike Ok, is NOT counted as
/// success by call_count.
enum class Mf26Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported };
Mf26Status last_status();
uint64_t call_count();

/// draft_batch fallback route (session_mtp.cpp:174): count <= 1 -> error_code 1 (the stock base draft_batch); !has_mtp
/// -> error_code 2 (the stock base draft_batch); batch_rows < count -> error_code 3 (the stock base draft_batch); else
/// use_batch = 1.
struct DraftBatchRouteCheck { bool use_batch; int error_code; };
DraftBatchRouteCheck blood_draft_batch_route(int64_t count, bool has_mtp, int64_t batch_rows);

/// Legacy mode 1 yields raw requested position, not the context-capped Session::keys_of bucket. The real consumer
/// keeps the bucket calculation in stock; no raw-position most_keys consumption.
struct DraftMostKeysCheck { uint64_t keys_at; uint64_t most_keys; };
DraftMostKeysCheck blood_draft_most_keys(uint64_t most, int64_t pos);

/// draft_io_fill (session_mtp.cpp:234-235 + session_mtp.cpp:333-334): for j < kMaxDrafts: io_h[j] = pos - 1 + j;
/// io_h[kMaxDrafts] = anchor (the anchor slot). is_anchor_slot / io_value.
struct DraftIoFillCheck { uint64_t is_anchor_slot; uint64_t io_value; };
DraftIoFillCheck blood_draft_io_fill(int64_t pos, uint64_t j, uint64_t k_max_drafts, uint64_t anchor);

/// draft_rows_grid (session_mtp.cpp:121-123,157 + session_mtp.cpp:283-284,308): per step j: tok_off = (kMaxDrafts + j)
/// * S (draft_rows) or kMaxDrafts + j (draft_chain single slot); pick_off = (kMaxDrafts + 1 + j) * S; lp_off = j * S *
/// kLogprobStride (draft_rows) or j * kLogprobStride (draft_chain). tok_off / pick_off / lp_off.
struct DraftRowsGridCheck { uint64_t tok_off; uint64_t pick_off; uint64_t lp_off; };
DraftRowsGridCheck blood_draft_rows_grid(uint64_t j, uint64_t k_max_drafts, uint64_t S, uint64_t k_logprob_stride,
                                         bool single_slot);

/// draft_ready clamp (session_mtp.cpp:315-327): n = min(n, drafts, kMaxDrafts); !has_mtp -> error_code 1
/// NotImplemented "mistral5: drafting is off (--spec below 2)"; n < 1 || pos < 1 || pos + n > context || !ensured_ok
/// -> n_out = 0 (no drafts, ok); stale || !settle_ok || mtp_next != pos - 1 -> n_out = 0; else n_out = n.
struct DraftReadyClampCheck { uint64_t n_out; int error_code; };
DraftReadyClampCheck blood_draft_ready_clamp(int64_t n, int64_t drafts, int64_t k_max_drafts, int64_t pos,
                                             int64_t context, bool ensured_ok, bool stale, bool settle_ok,
                                             int64_t mtp_next);

/// draft_begin graph key: keys_at is the already-computed context-capped bucket argument, not raw pos+n-2.
/// graph_key = (keys_at << kDraftGraphSuffixBits) | (n << 2) | (off_card << 1) | ram. keys_at / graph_key.
struct DraftBeginKeysCheck { uint64_t keys_at; uint64_t graph_key; };
DraftBeginKeysCheck blood_draft_begin_keys(uint64_t keys, uint64_t n, bool ram, bool off_card, int64_t pos);

/// draft_end read (session_mtp.cpp:375-384): n = min(pending, max_n); !has_mtp -> error_code 1 NotImplemented
/// "mistral5: drafting is off (--spec below 2)"; pending == 0 -> n_out = 0; ids_off = kMaxDrafts + 1 + i; conf_form =
/// draft_map ? 1 : 0 (a subset's probability, else a log probability). n_out / ids_off / conf_form.
struct DraftEndReadCheck { uint64_t n_out; uint64_t ids_off; uint64_t conf_form; };
DraftEndReadCheck blood_draft_end_read(int64_t pending, int64_t max_n, uint64_t k_max_drafts,
                                       uint64_t k_logprob_stride, bool has_draft_map, uint64_t i);

// These selectors are shared by the real consumer and the CPU regression. Each call
// has its own typed status; success in one field never suppresses fallback in another.
inline int32_t draft_io_or_stock(bool enabled, int64_t pos, uint64_t j, uint64_t k_max, int32_t anchor) {
    const int32_t stock = j >= k_max ? anchor : (int32_t) (pos - 1 + (int64_t) j);
    if (!enabled) return stock;
    const auto v = blood_draft_io_fill(pos, j, k_max, (uint64_t) anchor);
    return last_status() == Mf26Status::Ok ? (int32_t) v.io_value : stock;
}

inline DraftEndReadCheck draft_end_or_stock(bool enabled, int64_t pending, int64_t max_n, uint64_t k_max,
                                             uint64_t stride, bool map, uint64_t i) {
    const int64_t count = pending < max_n ? pending : max_n;
    const DraftEndReadCheck stock{count > 0 ? (uint64_t) count : 0, k_max + 1 + i, map ? 1u : 0u};
    if (!enabled) return stock;
    const auto v = blood_draft_end_read(pending, max_n, k_max, stride, map, i);
    // Only the copied draft output region is readable; never index a failed/invalid plan.
    if (last_status() != Mf26Status::Ok || v.ids_off < k_max + 1 ||
        v.ids_off - (k_max + 1) >= stock.n_out || v.conf_form > 1) return stock;
    return v;
}

// S is the allocated batch stride (1 for single slot), active_rows <= S.
// Both token and confidence reads have downstream copies sized for this same grid.
inline DraftRowsGridCheck draft_grid_or_stock(bool enabled, uint64_t j, uint64_t k_max,
                                                uint64_t S, uint64_t stride, uint64_t active_rows, bool single) {
    const DraftRowsGridCheck stock{(k_max + j) * S, (k_max + 1 + j) * S, j * S * stride};
    if (!enabled) return stock;
    const auto v = blood_draft_rows_grid(j, k_max, S, stride, single);
    const uint64_t io_count = (2 * k_max + 1) * S, lp_count = k_max * S * stride;
    const uint64_t lp_span = active_rows * stride;
    if (last_status() != Mf26Status::Ok || active_rows > S || lp_span > lp_count ||
        v.tok_off > io_count - active_rows || v.pick_off > io_count - active_rows ||
        v.lp_off > lp_count - lp_span) return stock;
    return v;
}

}  // namespace basalt::core::mf26
