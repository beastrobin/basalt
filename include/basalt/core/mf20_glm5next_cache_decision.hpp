#pragma once
// MF20: the GLM-5.2-Next actual cache planning / decision host control in pure Blood
// (blood_m193.dll mf20_glm5next_cache_decision), consumed by the stock glm5next prefill_plan.hpp (window_units,
// kda_units, max_chunk) and cache_buf.cpp (GlmCaches::alloc) under BLOOD_MF20_GLM5NEXT_CACHE_DECISION=1. Blood is the
// decision-maker for the GLM-5.2 session's cache planning / decision -- the window's 4-byte units of device scratch
// the forward pass allocates for a window of tokens over a context-token sequence (the per-token rows, the per-token
// hyper-connection coefficients and mix workspace, and the per-window pieces, of which the score row and the pool
// member table grow with the context), the KDA units a window of tokens takes for its KDA runs (kKdaRows tokens' conv
// rows and fronts at most, and none for one token), the longest window the free device memory can carry (kMargin of it
// left behind), the cache alloc strides (the KDA state / conv / MLA latent / indexer pooled keys / pending rows), the
// cache alloc bytes (the f_state / f_conv / f_latent / f_dlat / f_pooled / f_pend floats * 4) and the cache alloc
// validate (the empty geometry); C keeps the GPU kernel / launch and the OS IO (the cudaMalloc / cudaMemset / the
// forward / the KDA / the MLA / the indexer / the prompt_moe / the expert tier). This is the GLM-5.2 actual cache
// planning / decision host control (the glm5next session, BEYOND MF8's cache.cpp cache_dims / cache_bytes + cache.hpp
// n_pools + session.cpp running_bytes); MF8 did the GLM-5.2 session memory / cache planning, this is the GLM-5.2
// session's own cache planning / decision (the prefill plan's window_units / kda_units / max_chunk, the cache_buf's
// alloc strides / bytes / validate). The GLM pack is downloading (user, .xltd incomplete -- not read / not loaded),
// geometry/source-only, the formulas are geometry-driven.
// Compile macro BLOOD_MF20_GLM5NEXT_CACHE_DECISION ON + runtime env OFF keeps the full stock formula; a missing DLL or
// a Blood error falls back to stock (safe).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf20 {

/// True when BLOOD_MF20_GLM5NEXT_CACHE_DECISION=1. Default off keeps the stock GLM-5.2 cache planning / decision.
bool blood_mf20_enabled();

/// The typed run status of the last mf20_glm5next_cache_decision call (M281 pattern): Ok on a clean Blood result;
/// DllFail / BloodErr / Truncated / Exc / Unsupported mean "fall back to stock". Unsupported (rc = 2) is the
/// typed fallback for a decision the Blood cannot make exactly -- it falls back to stock and, unlike Ok, is NOT
/// counted as success by call_count.
enum class Mf20Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported };
Mf20Status last_status();
uint64_t call_count();

/// window_units (prefill_plan.hpp:39-99): the window's 4-byte units of device scratch the forward pass allocates for a
/// window of tokens over a context-token sequence. units (= T * per_token + context_rows + per_window + rounding).
struct WindowUnitsCheck { uint64_t units; };
WindowUnitsCheck blood_window_units(uint64_t n_embd, uint64_t n_head, uint64_t kda_head_dim, uint64_t idx_dim,
                                    uint64_t kpool, uint64_t idx_top_k, uint64_t kv_lora, uint64_t v_dim,
                                    uint64_t qk_dim, uint64_t q_lora, uint64_t idx_heads, uint64_t n_ff,
                                    uint64_t n_ff_exp, uint64_t n_shared, uint64_t n_expert, uint64_t n_used,
                                    uint64_t nextn, uint64_t conv, uint64_t context, uint64_t tokens);

/// kda_units (prefill_plan.hpp:104-108): the KDA units a window of tokens takes for its KDA runs. units (tokens <= 1 ->
/// 0; R = min(tokens, kKdaRows); D = n_head * kda_head_dim; units = ((conv - 1 + R) * 3 * D + R * (4 * D + 2 * n_head)
/// + 2 * 64)).
uint64_t blood_kda_units(uint64_t n_head, uint64_t kda_head_dim, uint64_t conv, uint64_t kKdaRows, uint64_t tokens);

/// max_chunk (prefill_plan.hpp:123-134): the longest window the free device memory can carry (kMargin of it left
/// behind). ok / chunk.
struct MaxChunkCheck { bool ok; uint64_t chunk; };
MaxChunkCheck blood_max_chunk(uint64_t n_embd, uint64_t n_head, uint64_t context, uint64_t free_bytes, uint64_t kMargin,
                              uint64_t kMaxChunk, uint64_t one, uint64_t zero, uint64_t extra_units_per_token);

/// cache_alloc_strides (cache_buf.cpp:23-60): the cache alloc strides. state_stride / conv_stride / mla_stride /
/// pooled_stride / pend_stride.
struct CacheAllocStridesCheck { uint64_t state_stride; uint64_t conv_stride; uint64_t mla_stride; uint64_t pooled_stride; uint64_t pend_stride; };
CacheAllocStridesCheck blood_cache_alloc_strides(uint64_t n_head, uint64_t head_dim, uint64_t conv, uint64_t context,
                                                 uint64_t kv_lora, uint64_t n_pools, uint64_t idx_dim, uint64_t kpool,
                                                 uint64_t kIndexerPendingRows);

/// cache_alloc_bytes (cache_buf.cpp:23-60): the cache alloc bytes. f_state / f_conv / f_latent / f_dlat / f_pooled /
/// f_pend / bytes (the floats * 4).
struct CacheAllocBytesCheck { uint64_t f_state; uint64_t f_conv; uint64_t f_latent; uint64_t f_dlat; uint64_t f_pooled; uint64_t f_pend; uint64_t bytes; };
CacheAllocBytesCheck blood_cache_alloc_bytes(uint64_t n_seq, uint64_t n_kda, uint64_t n_mla, uint64_t n_mla_draft,
                                             uint64_t n_idx, uint64_t state_stride, uint64_t conv_stride,
                                             uint64_t mla_stride, uint64_t dlat_stride, uint64_t pooled_stride,
                                             uint64_t pend_stride);

/// cache_alloc_validate (cache_buf.cpp:23-60): the cache alloc validate. ok / error_code (1 = "glm5next: cache alloc
/// with an empty geometry": n_seq <= 0 || context == 0 || (n_kda == 0 && n_mla == 0)).
struct CacheAllocValidateCheck { bool ok; int error_code; };
CacheAllocValidateCheck blood_cache_alloc_validate(int64_t n_seq, int64_t context, uint64_t n_kda, uint64_t n_mla);

}  // namespace basalt::core::mf20
