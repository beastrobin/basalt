#pragma once
// Production modes 0/1/2/3/6 only. Modes 4/5 remain compatibility ABI probes, not migrated consumers.
// MF59: the GLM5Next prompt_moe.cpp host lifecycle/scheduling/dispatch in pure Blood (blood_m193.dll
// mf59_glm5next_prompt_moe_host), consumed by the stock glm5next prompt_moe.cpp (the PromptMoe class: prompt_stage_stride,
// prompt_moe_usable, prompt_moe_fixed_bytes, rows_for, group_pairs, routed dispatch, ring slot) under
// BLOOD_MF59_GLM5NEXT_PROMPT_MOE_HOST=1. Blood is the decision-maker for the GLM5Next prompt_moe.cpp host
// lifecycle/scheduling/dispatch (BEYOND MF48's model.cpp host metadata + MF57's pack.cpp host planning + MF58's
// adapter.cpp host state + MF8's cache.cpp + MF20's prefill_plan.hpp/cache_buf.cpp + MF25/33/37's forward.cpp/session.cpp).
// The GLM5Next prompt_moe.cpp: the prompt stage stride (the staging stride is a multiple of every format's block and 16
// bytes, covering the largest blob); the prompt_moe usable validate (built && any expert && fits && up_type_match &&
// up_off_match && n_used <= kMaxExpertsPerToken); the prompt_moe fixed bytes (kPromptStages * (stage + 256 +
// (kPromptStageExperts+1)*4 + 256 + ptrs)); the prompt_moe rows (P * n_embd, where P = T * n_used); the group_pairs (the
// number of valid pairs); the routed dispatch validate (T <= cap_ && ids[p] < NE -> ok; else fail); the ring slot (il & 1).
// The stock consumer is src/models/glm5next/prompt_moe.cpp. Guarded versioned ABI (Mf57To59CheckedAbi from mf57_59_checked_abi.hpp
// -- same header MF48/MF53/MF54/MF57/MF58 use), runtime default OFF (BLOOD_MF59_GLM5NEXT_PROMPT_MOE_HOST), macro
// ON/OFF/ZERO, thread registration + both native/Blood traps, bounded error 512 bytes, per-mode output 8 bytes. No GPU/
// real model/production/BF16/CUDA/download/push. GLM weights verified but do not load (synthetic metadata
// fixtures only). Don't duplicate MF48/MF57/MF58/MF8/MF20/MF25/MF33/MF37. Pure Blood output actually consumed (the blood
// result is used when Ok; else stock).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf59 {

/// True when BLOOD_MF59_GLM5NEXT_PROMPT_MOE_HOST=1. Default off (ZERO) keeps the stock GLM5Next prompt_moe.cpp host
/// lifecycle/scheduling/dispatch.
bool blood_mf59_enabled();

/// The typed run status of the last mf59_glm5next_prompt_moe_host call (guarded versioned ABI): Ok on a clean Blood
/// result; DllFail / BloodErr / Truncated / Exc / Unsupported / Disabled / ThreadFail / Trap / InvalidOutput mean "fall
/// back to stock". thread_local Mf59Status (each thread's last_status is its own).
enum class Mf59Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported, Disabled, ThreadFail, Trap, InvalidOutput, AbiMismatch };
Mf59Status last_status();
uint64_t call_count();

/// prompt_moe.cpp:45-55 prompt_stage_stride: blob ? (blob + unit - 1) / unit * unit : 0 (the staging stride is a multiple
/// of every format's block and 16 bytes, covering the largest blob; unit 0 -> 0).
uint64_t blood_prompt_stage_stride_validate(uint64_t unit, uint64_t blob);

/// prompt_moe.cpp:57-70 prompt_moe_usable: built && any && fits && up_type_match && up_off_match && n_used_le_max -> 1
/// (usable); else 0.
int64_t blood_prompt_moe_usable_validate(uint64_t built, uint64_t any, uint64_t fits, uint64_t up_type_match,
                                          uint64_t up_off_match, uint64_t n_used_le_max);

/// prompt_moe.cpp:72-77 prompt_moe_fixed_bytes: usable -> kPromptStages * (stage + 256 + (kPromptStageExperts+1)*4 + 256
/// + ptrs); else 0.
uint64_t blood_prompt_moe_fixed_bytes_validate(uint64_t usable, uint64_t stage, uint64_t ptrs, uint64_t kPromptStages,
                                                uint64_t kPromptStageExperts);

/// prompt_moe.cpp:153-167 rows_for: rows = P * n_embd, where P = T * n_used.
uint64_t blood_prompt_moe_rows_validate(uint64_t T, uint64_t n_used, uint64_t n_embd);

/// prompt_moe.cpp:189-201 group_pairs: the grouped pairs count (the number of pairs with ids[p] >= 0, capped at P).
uint64_t blood_group_pairs_validate(uint64_t P, uint64_t valid_count);

/// prompt_moe.cpp:283-291 routed dispatch: T <= cap_ && ids[p] < NE -> 1 (ok); else 0 (fail).
int64_t blood_routed_dispatch_validate(uint64_t T_le_cap, uint64_t ids_max_lt_NE);

/// prompt_moe.cpp:623/671 ring slot: il & 1 (the two ring slots alternate by layer).
uint64_t blood_ring_slot_validate(uint64_t il);

}  // namespace basalt::core::mf59