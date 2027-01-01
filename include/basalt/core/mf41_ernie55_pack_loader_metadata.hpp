#pragma once
// MF41: the ERNIE55 host-side loader / metadata operations in pure Blood (blood_m193.dll mf41_ernie55_pack_loader_metadata),
// consumed by the stock ernie55 pack.cpp (is_exl3_or_pair1, valid_expert_pair, f32_range_is_bf16) under
// BLOOD_MF41_ERNIE55_PACK_LOADER_METADATA=1. Blood is the decision-maker for the ERNIE55 host-side loader / metadata
// operations (BEYOND MF9's ERNIE55 session memory planning (context_policy.hpp DSA bytes per position / bytes per position /
// elastic base positions / startup positions / startup KV bytes), MF15's ERNIE55 session_state (444 lines), MF18's ERNIE55
// session_decode / session_forward / session_prompt (decode_window / draft_end / prefill_chunk)). The host-side loader /
// metadata operations (the is_exl3_or_pair1 expert check, the valid_expert_pair MXFP4 / exl3 / stq pair checks + total, the
// f32_range_is_bf16 validate + exact check); C keeps the actual OS IO / kernel calls (the exl3_supported / stq_pair_supported
// kernel functions, the pread_all / the file read / the GGML type ids). This is the ERNIE55 pack loader / metadata lifecycle
// (BEYOND MF9 / MF15 / MF18). Pure Blood output actually consumed (the blood result is used when Ok; else stock).
// Independent CPU stock and mixed-error tests with legal sentinel, actual macro-on/off compile. No CUDA/device operations,
// Source provenance comment omitted.
// runtime env OFF keeps the full stock formula; a missing DLL or a Blood error falls back to stock (safe).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf41 {

/// True when BLOOD_MF41_ERNIE55_PACK_LOADER_METADATA=1. Default off keeps the stock ERNIE55 host-side loader / metadata
/// operations.
bool blood_mf41_enabled();

/// The typed run status of the last mf41_ernie55_pack_loader_metadata call (M281 pattern): Ok on a clean Blood result;
/// DllFail / BloodErr / Truncated / Exc / Unsupported mean "fall back to stock". Unsupported (rc = 2) is the typed fallback
/// for a decision the Blood cannot make exactly -- it falls back to stock and, unlike Ok, is NOT counted as success by
/// call_count.
enum class Mf41Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported };
Mf41Status last_status();
uint64_t call_count();

/// pack.cpp:113-115 is_exl3_or_pair1: exl3_supported || stq_pair_supported -> 1; else 0 (the EXL3/pair1 expert check;
/// exl3_supported / stq_pair_supported are kernel functions, the blood decides the OR).
uint64_t blood_is_exl3_or_pair1(uint64_t exl3_supported, uint64_t stq_pair_supported);

/// pack.cpp:117-121 valid_expert_pair MXFP4 pair: gu == GGML_TYPE_MXFP4 && d == GGML_TYPE_MXFP4 -> 1 (valid); else 0.
uint64_t blood_valid_expert_pair_mxfp4(uint64_t gu_is_mxfp4, uint64_t d_is_mxfp4);

/// pack.cpp:119-120 valid_expert_pair exl3 pair: exl3_supported(gu) && exl3_supported(d) -> 1; else 0.
uint64_t blood_valid_expert_pair_exl3(uint64_t exl3_gu, uint64_t exl3_d);

/// pack.cpp:120-121 valid_expert_pair stq pair: stq_pair_supported(gu) && stq_pair_supported(d) -> 1; else 0.
uint64_t blood_valid_expert_pair_stq(uint64_t stq_gu, uint64_t stq_d);

/// pack.cpp:117-121 valid_expert_pair total: mxfp4_pair || exl3_pair || stq_pair -> 1 (valid); else 0.
uint64_t blood_valid_expert_pair_total(uint64_t mxfp4_pair, uint64_t exl3_pair, uint64_t stq_pair);

/// pack.cpp:265-267 f32_range_bf16_validate: fd < 0 || bytes == 0 || bytes % 4 != 0 -> 1 (skip, return true); else 0 (proceed
/// to the bf16 check) (the f32_range_is_bf16 early return validate).
uint64_t blood_f32_range_bf16_validate(int64_t fd, uint64_t bytes);

/// pack.cpp:278-287 f32_range_bf16_exact: any_low_bits_nonzero -> 0 (not exact); else 1 (exact) (the f32_range_is_bf16 exact
/// result: if any f32 has (buf[i] & 0xFFFF) != 0, exact = false).
uint64_t blood_f32_range_bf16_exact(uint64_t any_low_bits_nonzero);

}  // namespace basalt::core::mf41
