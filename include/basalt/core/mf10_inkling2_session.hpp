#pragma once
// MF10: the Inkling-2 session / layer-split / cache planning in pure Blood (blood_m193.dll
// mf10_inkling2_session), consumed by the stock inkling2 memory_plan.cpp (layer_dense_bytes, split_visit_kv,
// split_bytes s.layer, plan_memory p.experts_total_bytes / p.host.pinned) + caches.hpp (visit_cells) under
// BLOOD_MF10_INKLING2_SESSION=1. Blood is the decision-maker for the Inkling-2 start's layer split sizing -- the
// layer's dense bytes (the fused projection, the output rows, their scale planes, the BF16 trunk), the split visit
// KV (a sliding-window visit's rings in every slot; a full visit's cells in the card's KV pool, at least one slot at
// the whole context or every slot at one granule), the visit cells, the layer split's share, the experts' total bytes
// and the host-pinned bytes; C keeps the device memory, the CUDA streams and the model state. This is the Inkling-2
// session/cache/geometry/scheduling module (the layer split sizing + the visit cells + the experts / host pinned
// bytes), not covered by M265 (DeepSeek v4) / M291 and not the tier rules. The Inkling-2 pack is downloaded
// Source provenance comment omitted.
// geometry-driven, not pack-driven. Compile macro BLOOD_MF10_INKLING2_SESSION ON + runtime env OFF keeps the full
// stock formula; a missing DLL or a Blood error falls back to stock (safe).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf10 {

/// True when BLOOD_MF10_INKLING2_SESSION=1. Default off keeps the stock inkling2 session / layer-split planning.
bool blood_mf10_enabled();

/// The typed run status of the last mf10_inkling2_session call (M281 pattern): Ok on a clean Blood result;
/// DllFail / BloodErr / Truncated / Exc / Unsupported mean "fall back to stock". Unsupported (rc = 2) is the
/// typed fallback for a decision the Blood cannot make exactly -- it falls back to stock and, unlike Ok, is NOT
/// counted as success by call_count.
enum class Mf10Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported };
Mf10Status last_status();
uint64_t call_count();

/// layer_dense_bytes (memory_plan.cpp:30-35): kProj * kQ8Row + n_embd * (3072 / 32 * 34) + scale_plane_bytes(kProjQ,
/// n_embd) + 2 * scale_plane_bytes(kProjKV, n_embd) + scale_plane_bytes(n_embd, 3072) + (bf16_trunk ? kProj * n_embd
/// * 2 : 0). spq / spkv / spn are the scale_plane_bytes results (the host computes them from prefill::q8).
uint64_t blood_layer_dense_bytes(int64_t n_embd, int64_t k_proj, int64_t k_q8_row, uint64_t spq, uint64_t spkv,
                                 uint64_t spn, bool bf16_trunk);
/// split_visit_kv (memory_plan.cpp:41-45): cells = kKvHeads * kv_cache_row_bytes * want; full = (cells + gran - 1) /
/// gran * gran; swa ? visit_cache_bytes * n_sess : 2 * max(full, n_sess * gran).
uint64_t blood_split_visit_kv(int64_t k_kv_heads, uint64_t kv_row_bytes, int64_t want, uint64_t n_sess, bool swa,
                              uint64_t gran, uint64_t visit_cache_bytes);
/// visit_cells (caches.hpp:15-17): ring ? min(window, context) + kDecodeRows : context.
uint64_t blood_visit_cells(bool ring, int64_t window, int64_t context, int64_t k_decode_rows);
/// expert_layer_bytes (memory_plan.cpp:73-74 split_bytes s.layer[l]): n_expert * expert_stride + dense + visits *
/// split_visit_kv.
uint64_t blood_expert_layer_bytes(int64_t n_expert, uint64_t expert_stride, uint64_t dense, int64_t visits,
                                  uint64_t split_visit_kv);
/// experts_total_bytes (memory_plan.cpp:126 plan_memory p.experts_total_bytes): n_layers * n_expert * blob_bytes.
uint64_t blood_experts_total_bytes(int64_t n_layers, int64_t n_expert, uint64_t blob_bytes);
/// host_pinned_bytes (memory_plan.cpp:130 plan_memory p.host.pinned): n_vocab * n_embd * 2 + (vision ? vision_size : 0).
uint64_t blood_host_pinned_bytes(int64_t n_vocab, int64_t n_embd, uint64_t vision_size);

}  // namespace basalt::core::mf10
