#pragma once
// MF25: the GLM5Next forward.cpp actual host layer visit / cache / adapter / draft / state shape in pure Blood
// (blood_m193.dll mf25_glm5next_forward_host), consumed by the stock glm5next forward.cpp GlmForward::GlmForward
// geometry validate, draft_selection_stride, kda_first_floats, run's validate / layer visit, checkpoint_bytes under
// BLOOD_MF25_GLM5NEXT_FORWARD_HOST=1. Blood is the decision-maker for the GLM5Next forward.cpp actual host layer visit
// / cache / adapter / draft / state shape -- the geometry validate (the pack's geometry is not usable / the sparse-MLA
// kernels want kv_lora_rank == 512 and head_count % 8 == 0 / a geometry the kernels refuse / the pack's
// kda.gate_lower_bound / the router wants n_embd % 128 and n_expert % 32), the draft selection stride (the indexer's
// pools, the selected cells), the KDA first floats (one KDA layer's saved state and conv window), the run's validate
// (the empty window / the indexer's pending-window bookkeeping is kept for one sequence at a time / the window reaches
// position past the context), the run's layer visit (is_mla -> mla_attention else kda_attention) and the checkpoint
// bytes (the drafter's hidden + cells + the vocab); C keeps the GPU kernel / launch and the OS IO (the cudaMalloc /
// cudaMemcpy / cudaMemset / the hc_mixes / the hc_pre_rms_norm / the hc_post / the mla_attention / the kda_attention /
// the mlp / the embed / the proj / the mtp_rows / the window_sync::host_sync / the cell_expand_n_sel). This is the
// GLM5Next forward.cpp actual host layer visit / cache / adapter / draft / state shape (the glm5next forward, BEYOND
// MF20's prefill_plan.hpp window_units / kda_units / max_chunk + cache_buf.cpp GlmCaches::alloc and MF8's cache.hpp /
// cache.cpp / session.cpp); MF20 did the GLM5Next cache planning / decision host control, MF8 did the GLM5Next
// session memory / cache planning, this is the GLM5Next forward.cpp actual host layer visit / cache / adapter / draft /
// state shape. Focus coherent host path, don't duplicate MF8 / MF20 or TK. The GLM pack is incomplete (user
// downloading .xltd, unavailable until Root confirms SHA, never inspect .xltd); the pack is read-only metadata (not
// loaded), the formulas are geometry-driven. Source / geometry CPU only. Compile macro BLOOD_MF25_GLM5NEXT_FORWARD_HOST
// ON + runtime env OFF keeps the full stock formula; a missing DLL or a Blood error falls back to stock (safe).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf25 {

/// True when BLOOD_MF25_GLM5NEXT_FORWARD_HOST=1. Default off keeps the stock GLM5Next forward.cpp actual host layer
/// visit / cache / adapter / draft / state shape.
bool blood_mf25_enabled();

/// The typed run status of the last mf25_glm5next_forward_host call (M281 pattern): Ok on a clean Blood result;
/// DllFail / BloodErr / Truncated / Exc / Unsupported mean "fall back to stock". Unsupported (rc = 2) is the typed
/// fallback for a decision the Blood cannot make exactly -- it falls back to stock and, unlike Ok, is NOT counted as
/// success by call_count.
enum class Mf25Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported };
Mf25Status last_status();
uint64_t call_count();

/// GlmForward::GlmForward geometry validate (forward.cpp:74-112). ok / error_code (1 = Error "glm5next forward: the
/// pack's geometry is not usable", E <= 0 || D <= 0 || n_vocab <= 0 || kpool <= 0 || idx_top_k <= 0 || conv < 2 ||
/// kda_head_dim > 1024; 2 = Error "glm5next forward: the sparse-MLA kernels want kv_lora_rank == 512 and head_count %
/// 8 == 0", kv_lora != 512 || n_head % 8; 3 = Error "glm5next forward: a geometry the kernels refuse", kda_head_dim >
/// 256 || kda_head_dim % 4 || idx_dim % 4 || v_dim % 4 || kv_lora % 4 || idx_top_k / kpool > 2048; 4 = Error "glm5next
/// forward: the pack's kda.gate_lower_bound is ... but the KDA kernel is built for ...", gate_lower_bound !=
/// kGateLowerBound; 5 = Error "glm5next forward: a geometry the kernels refuse - the router wants n_embd % 128 and
/// n_expert % 32, the fp32 product wants every input width a multiple of 16", E % 128 || n_expert % 32 || D % 16 || E
/// % 16).
struct GeometryValidateCheck { bool ok; int error_code; };
GeometryValidateCheck blood_geometry_validate(int64_t n_embd, int64_t D, int64_t n_vocab, int64_t kpool,
                                              int64_t idx_top_k, int64_t conv, int64_t kda_head_dim, int64_t kv_lora,
                                              int64_t n_head, int64_t idx_dim, int64_t v_dim, int64_t n_expert,
                                              int64_t gate_lower_bound);

/// draft_selection_stride (forward.cpp:61-64): pools = context / kpool; n_sel = max(1, min(pools, idx_top_k / kpool));
/// stride = kpool * n_sel (the draft selection stride, cell_expand_n_sel(kpool, n_sel, true) -> kpool * n_sel).
uint64_t blood_draft_selection_stride(uint64_t context, uint64_t kpool, uint64_t idx_top_k);

/// kda_first_floats (forward.cpp:69-72): D = n_head * kda_head_dim; return D * kda_head_dim + 3 * (conv > 0 ? conv - 1
/// : 0) * D (one KDA layer's saved state and conv window, as kda_first_ keeps them).
uint64_t blood_kda_first_floats(uint64_t n_head, uint64_t kda_head_dim, int64_t conv);

/// run validate (forward.cpp:545-558): n_tokens <= 0 -> error_code 1 Error "glm5next forward: an empty window"; seq !=
/// 0 -> error_code 2 Error "glm5next forward: the indexer's pending-window bookkeeping is kept for one sequence at a
/// time"; pos < 0 || pos + n_tokens > context -> error_code 3 Error "glm5next forward: the window reaches position ...
/// past the ...-token context"; else ok.
struct ForwardRunValidateCheck { bool ok; int error_code; };
ForwardRunValidateCheck blood_forward_run_validate(int64_t n_tokens, int64_t pos, int64_t context, int64_t seq);

/// run layer visit (forward.cpp:606-624): is_mla(layer) -> mla_attention (visit_kind 1) else kda_attention
/// (visit_kind 0); the run's layer visit (the per-layer staging / attn / mlp / conv / gdn / attention / expert /
/// routing). is_mla_layer / visit_kind / layer.
struct ForwardLayerVisitCheck { uint64_t is_mla_layer; uint64_t visit_kind; uint64_t layer; };
ForwardLayerVisitCheck blood_forward_layer_visit(uint64_t layer, uint64_t n_model_layers, bool is_mla);

/// checkpoint_bytes (forward.cpp:506-509): nextn > 0 ? 2 * 4 + (n_embd + draft_selection_stride(context, kpool,
/// idx_top_k)) * 4 : 0 (the drafter's hidden + cells + the vocab).
uint64_t blood_checkpoint_bytes(int64_t nextn, uint64_t n_embd, uint64_t context, uint64_t kpool, uint64_t idx_top_k);

}  // namespace basalt::core::mf25
