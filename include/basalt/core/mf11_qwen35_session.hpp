#pragma once
// MF11: the Qwen3.5 / Qwen3.8 dense runtime loader memory plan / sizing in pure Blood (blood_m193.dll
// mf11_qwen35_session), consumed by the stock qwen35 loaded.cpp (weight_bytes, split_keep) + memory_plan.cpp
// (plan_split_memory kv.layer session_layer_bytes, plan_memory moe layer bytes / need_b / copies_layer) under
// BLOOD_MF11_QWEN35_SESSION=1. Blood is the decision-maker for the Qwen3.5 start's loader memory plan / sizing --
// the device bytes a weight takes (its payload in its card's weight block, 256-byte aligned), what a split keeps free
// on a card (a margin on every card, and the reserve beside it on the main card), the per-layer session bytes (slots
// * the dense session_layer_bytes), the MoE layer bytes (blob_bytes(n_embd, moe_ff) * moe_experts), the plan_load's
// need (shared_bytes + (kv_pool ? full_s : sessions * full_s)) and the copies a layer's projections / drafter add; C
// keeps the device memory, the CUDA streams and the model state. This is the Qwen3.5 / Qwen3.8 dense runtime loader
// memory plan / sizing module, not covered by M265 (DeepSeek v4) and not the tier rules. The four-family tokenizer
// is NOT re-migrated (shared across the four families). Compile macro BLOOD_MF11_QWEN35_SESSION ON + runtime env OFF
// keeps the full stock formula; a missing DLL or a Blood error falls back to stock (safe).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf11 {

/// True when BLOOD_MF11_QWEN35_SESSION=1. Default off keeps the stock qwen35 loader memory plan / sizing.
bool blood_mf11_enabled();

/// The typed run status of the last mf11_qwen35_session call (M281 pattern): Ok on a clean Blood result;
/// DllFail / BloodErr / Truncated / Exc / Unsupported mean "fall back to stock". Unsupported (rc = 2) is the
/// typed fallback for a decision the Blood cannot make exactly -- it falls back to stock and, unlike Ok, is NOT
/// counted as success by call_count.
enum class Mf11Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported };
Mf11Status last_status();
uint64_t call_count();

/// weight_bytes (loaded.cpp:21): (tensor_payload_bytes(t) + 255) & ~255 (the device bytes a weight takes: its
/// payload in its card's weight block, 256-byte aligned).
uint64_t blood_weight_bytes(uint64_t payload_bytes);
/// split_keep (loaded.cpp:70): ((card == 0 ? max(reserve_mib, 0) : 0) + 512) << 20 (a 512 MiB margin on every
/// card, and the reserve beside it on the main card).
uint64_t blood_split_keep(int64_t card, int64_t reserve_mib);
/// session_layer_bytes (memory_plan.cpp:30 plan_split_memory kv.layer): slots * per_slot (the per-layer session
/// bytes = slots * the dense session_layer_bytes).
uint64_t blood_session_layer_bytes(uint64_t slots, uint64_t per_slot);
/// moe_layer_bytes (memory_plan.cpp:111 plan_memory): blob_bytes * moe_experts (the MoE layer's bytes, every routed
/// expert on the card in one allocation).
uint64_t blood_moe_layer_bytes(uint64_t blob_bytes, uint64_t moe_experts);
/// need_b (memory_plan.cpp:155-156 plan_memory): shared_bytes + (kv_pool ? full_s : sessions * full_s) (plan_load's
/// need against what the weights leave).
uint64_t blood_need_b(uint64_t shared_bytes, uint64_t full_s, bool kv_pool, uint64_t sessions);
/// copies_layer (memory_plan.cpp:114 plan_memory): copies_per_layer * layers (the per-layer copies a layer's
/// projections / drafter add).
uint64_t blood_copies_layer(uint64_t copies_per_layer, uint64_t layers);

}  // namespace basalt::core::mf11
