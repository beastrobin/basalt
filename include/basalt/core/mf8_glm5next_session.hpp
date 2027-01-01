#pragma once
// MF8: the GLM5Next session memory / cache planning in pure Blood (blood_m193.dll mf8_glm5next_session),
// consumed by the stock glm5next cache.cpp (cache_dims, cache_bytes) + cache.hpp (CacheDims::n_pools) +
// session.cpp (the checkpoint / parked conversation state) under BLOOD_MF8_GLM5NEXT_SESSION=1. Blood is the
// decision-maker for the three caches a glm5-next session keeps per sequence (KDA linear-attn recurrent state +
// causal-conv windows, MLA sparse latent, DSA indexer pooled keys + the incomplete pool's pending keys/gates), the
// cache dims from the geometry, the fp32 cache bytes, the pools a context-token sequence fills, and the checkpoint
// / parked conversation state; C keeps the device memory, the CUDA streams and the model state. This is the
// GLM5Next session/memory/control module (the cache sizing + the state restoration), not covered by M265 (DeepSeek
// v4) and not the tier rules. GLM5Next has no local pack, so this is verified on CPU with a synthetic geometry /
// fixture only -- GPU unverified. Compile macro BLOOD_MF8_GLM5NEXT_SESSION ON + runtime env OFF keeps the full
// stock formula; a missing DLL or a Blood error falls back to stock (safe).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf8 {

/// True when BLOOD_MF8_GLM5NEXT_SESSION=1. Default off keeps the stock glm5next cache planning.
bool blood_mf8_enabled();

/// The typed run status of the last mf8_glm5next_session call (M281 pattern): Ok on a clean Blood result;
/// DllFail / BloodErr / Truncated / Exc / Unsupported mean "fall back to stock". Unsupported (rc = 2) is the
/// typed fallback for a decision the Blood cannot make exactly -- it falls back to stock and, unlike Ok, is NOT
/// counted as success by call_count.
enum class Mf8Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported };
Mf8Status last_status();
uint64_t call_count();

/// The cache dims elems (cache.cpp:6-36 cache_dims): the per-cache element counts.
struct CacheDimsElems {
    uint64_t kda_state_elems = 0, kda_conv_elems = 0, mla_latent_elems = 0;
    uint64_t draft_latent_elems = 0, idx_pooled_elems = 0, idx_pending_elems = 0;
};

/// cache_dims elems (cache.cpp:6-36): state_per_layer = n_head * head_dim * head_dim; conv_per_layer = 3 * (conv > 0
/// ? conv - 1 : 0) * n_head * head_dim; kda_state_elems = n_kda * state_per_layer; kda_conv_elems = n_kda *
/// conv_per_layer; mla_latent_elems = n_mla * kv_lora; draft_latent_elems = nextn > 0 ? nextn * kv_lora : 0;
/// idx_pooled_elems = n_idx * idx_dim; idx_pending_elems = n_idx * idx_dim * 2 * (kpool > 1 ? kpool - 1 : 0).
CacheDimsElems blood_cache_dims_elems(int64_t n_kda, int64_t n_mla, int64_t n_idx, int64_t n_head, int64_t head_dim,
                                      int64_t conv, int64_t kv_lora, int64_t idx_dim, int64_t kpool, int64_t nextn);
/// cache_bytes (cache.cpp:38-44): n_seq <= 0 -> 0; per_seq = kda_state_elems + kda_conv_elems + idx_pending_elems +
/// context * (mla_latent_elems + draft_latent_elems) + n_pools * idx_pooled_elems; return n_seq * per_seq * 4 (fp32).
uint64_t blood_cache_bytes(uint64_t kda_state_elems, uint64_t kda_conv_elems, uint64_t idx_pending_elems,
                           uint64_t mla_latent_elems, uint64_t draft_latent_elems, uint64_t idx_pooled_elems,
                           uint64_t n_pools, uint64_t context, uint64_t n_seq);
/// n_pools (cache.hpp:45 CacheDims::n_pools): kpool > 0 ? context / kpool : 0.
uint64_t blood_n_pools(uint64_t context, uint64_t kpool);
/// state_restoration_bytes: the checkpoint / parked conversation state (the state not indexed by position: the KDA
/// recurrent state + conv windows + the indexer's pending window) = n_seq * (kda_state_elems + kda_conv_elems +
/// idx_pending_elems) * 4.
uint64_t blood_state_restoration_bytes(uint64_t kda_state_elems, uint64_t kda_conv_elems, uint64_t idx_pending_elems,
                                       uint64_t n_seq);

}  // namespace basalt::core::mf8
