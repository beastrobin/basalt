#pragma once
// MF45: the Inkling2 dflash2/dspark host planning + effective metadata in pure Blood (blood_m193.dll
// mf45_inkling2_dflash2_dspark_host_planning), consumed by the stock inkling2 dflash2.cpp (dflash2_plan, dflash2_session_bytes,
// dflash2_pool_bytes, load_draft_vocab) + meta.hpp (validate_meta, describe_meta) under
// BLOOD_MF45_INKLING2_DFLASH2_DSPARK_HOST_PLANNING=1. Blood is the decision-maker for the Inkling2 dflash2/dspark host
// planning + effective metadata (BEYOND MF10's Inkling2 session memory planning (memory_plan.cpp layer dense bytes / split
// visit kv / layer split's share / experts' total bytes + caches.hpp visit_cells), MF16's Inkling2 session_state, MF17's
// Inkling2 session_decode / session_forward / session_prompt (decode window validate / decode window chunks / lookups
// increment), MF42's Inkling2 adapter.cpp reads_beside + cpu_experts.cpp CpuExperts::make geometry validate / expert format
// validate / leave / run max_peer_rows / run peer kind / serve take_rows). The dflash2/dspark host planning + effective
// metadata (the dflash2_plan validate: the DFlash 2 layout validation; the dflash2_plan targets validate: the target visits
// validation (in order within the target's visits + the last target is the target's final normed state); the
// dflash2_session_bytes: present ? 4096 : 0; the dflash2_pool_bytes: b = min(ring_cells, positions + kDf2Block) * kDf2KV * 2;
// return n_layers * 2 * ((b + gran - 1) / gran * gran); the load_draft_vocab_validate: path == "none" -> empty; else load;
// the validate_meta: the arch check + the key_u == 0 check; the describe_meta: the n_vocab from tokenizer.ggml.tokens count);
// C keeps the actual device launches / OS IO / GGUF meta reading (the cudaMalloc / the cudaFree / the cudaHostAlloc / the
// cudaHostGetDevicePointer / the cudaMemcpyAsync / the cudaStreamSynchronize / the gg.get / the MetaValue / the key_u / the
// read_draft_vocab / the wgemm / the nvfp4p / the q8_bytes). This is the Inkling2 dflash2/dspark host planning + effective
// metadata (BEYOND MF10 / MF16 / MF17 / MF42). Pure Blood output actually consumed (the blood result is used when Ok; else
// stock). Actual consumed output, independent CPU differential + legal changed sentinel and partial failure, typed fallback,
// Source provenance comment omitted.
// BLOOD_MF45_INKLING2_DFLASH2_DSPARK_HOST_PLANNING ON + runtime env OFF keeps the full stock formula; a missing DLL or a
// Blood error falls back to stock (safe).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf45 {

/// True when BLOOD_MF45_INKLING2_DFLASH2_DSPARK_HOST_PLANNING=1. Default off keeps the stock Inkling2 dflash2/dspark host
/// planning + effective metadata.
bool blood_mf45_enabled();

/// The typed run status of the last mf45_inkling2_dflash2_dspark_host_planning call (M281 pattern): Ok on a clean Blood
/// result; DllFail / BloodErr / Truncated / Exc / Unsupported mean "fall back to stock". Unsupported (rc = 2) is the typed
/// fallback for a decision the Blood cannot make exactly -- it falls back to stock and, unlike Ok, is NOT counted as success
/// by call_count.
enum class Mf45Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported };
Mf45Status last_status();
uint64_t call_count();

/// dflash2.cpp:117-123 dflash2_plan validate: n_layers < 1 || n_layers > kDf2MaxLayers || block != kDf2Block || n_head !=
/// kDf2Heads || n_head_kv != kDf2KvHeads || head_dim != kDf2HeadDim || conv_kernel != 2 || conv_group != kDf2ConvGroup ||
/// selector_rank != kDf2Rank || selector_top_k != kDf2TopK || n_ff <= 0 || n_ff % 256 || window <= 0 || mask_id < 0 || mask_id
/// >= n_vocab || targets_size != kDf2Targets || n_embd != kE -> 1 (fail); else 0 (pass) (the DFlash 2 layout validation).
uint64_t blood_dflash2_plan_validate(int64_t n_layers, int64_t kDf2MaxLayers, int64_t block, int64_t kDf2Block, int64_t n_head,
                                     int64_t kDf2Heads, int64_t n_head_kv, int64_t kDf2KvHeads, int64_t head_dim,
                                     int64_t kDf2HeadDim, int64_t conv_kernel, int64_t conv_group, int64_t kDf2ConvGroup,
                                     int64_t selector_rank, int64_t kDf2Rank, int64_t selector_top_k, int64_t kDf2TopK,
                                     int64_t n_ff, int64_t window, int64_t mask_id, int64_t n_vocab, int64_t targets_size,
                                     int64_t kDf2Targets, int64_t n_embd, int64_t kE);

/// dflash2.cpp:124-129 dflash2_plan targets validate: targets_in_order && last_target_is_final -> 1 (ok); else 0 (the target
/// visits validation: in order within the target's visits + the last target is the target's final normed state).
uint64_t blood_dflash2_targets_validate(uint64_t targets_in_order, uint64_t last_target_is_final);

/// dflash2.cpp:381 dflash2_session_bytes: present -> 4096; else 0.
uint64_t blood_dflash2_session_bytes(uint64_t present);

/// dflash2.cpp:383-388 dflash2_pool_bytes: b = min(ring_cells, positions + kDf2Block) * kDf2KV * 2; return n_layers * 2 *
/// ((b + gran - 1) / gran * gran).
uint64_t blood_dflash2_pool_bytes(uint64_t ring_cells, uint64_t positions, uint64_t kDf2Block, uint64_t kDf2KV,
                                  uint64_t n_layers, uint64_t gran);

/// dflash2.cpp:91 load_draft_vocab_validate: path == "none" -> 0 (empty); else 1 (load).
uint64_t blood_load_draft_vocab_validate(uint64_t path_is_none);

/// meta.hpp:19-27 validate_meta: arch_ok && keys_nonzero -> 1 (ok); else 0 (the arch check + the key_u == 0 check for
/// block_count / embedding_length / expert_count / expert_used_count / expert_feed_forward_length / loop.start / loop.end /
/// loop.count / attention.sliding_window).
uint64_t blood_validate_meta_arch(uint64_t arch_ok, uint64_t keys_nonzero);

/// meta.hpp:29-40 describe_meta: has_tokens -> n_vocab; else 0 (the n_vocab from tokenizer.ggml.tokens count).
uint64_t blood_describe_meta_n_vocab(uint64_t has_tokens, uint64_t n_vocab);

}  // namespace basalt::core::mf45
