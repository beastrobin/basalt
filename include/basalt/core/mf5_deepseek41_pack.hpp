#pragma once
// MF5: the DeepSeek-V4.1 loader pack geometry in pure Blood (blood_m193.dll mf5_deepseek41_pack), consumed by
// the stock deepseek41 pack.hpp (ExpertLayer total_bytes / blob_offset / blob_size / gu_type_of / d_type_of,
// the Engram table bytes, is_router_weight) under BLOOD_MF5_DEEPSEEK41_PACK=1. Blood is the decision-maker for
// the experts layout (the per-expert vs uniform blob size / offset / type), the Engram table bytes and the
// router-weight suffix check; C keeps the file I/O, the CUDA streams and the model state. This is the DeepSeek v4
// loader pack geometry (host scheduling/geometry), not covered by M265 (the model-side batch integration /
// prefill) and not the tier rules. Compile macro BLOOD_MF5_DEEPSEEK41_PACK ON + runtime env OFF keeps the full
// stock formula; a missing DLL or a Blood error falls back to stock (safe).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf5 {

/// True when BLOOD_MF5_DEEPSEEK41_PACK=1. Default off keeps the stock deepseek41 pack geometry.
bool blood_mf5_enabled();

/// The typed run status of the last mf5_deepseek41_pack call (M281 pattern): Ok on a clean Blood result;
/// DllFail / BloodErr / Truncated / Exc / Unsupported mean "fall back to stock". Unsupported (rc = 2) is the
/// typed fallback for a decision the Blood cannot make exactly -- it falls back to stock and, unlike Ok, is NOT
/// counted as success by call_count.
enum class Mf5Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported };
Mf5Status last_status();
uint64_t call_count();

/// ExpertLayer::total_bytes (pack.hpp:56-61): has_per_expert ? sum(expert_bytes) : blob_bytes * n_expert.
uint64_t blood_expert_total_bytes(uint64_t blob_bytes, bool has_per_expert, uint64_t expert_bytes_sum, int64_t n_expert);
/// ExpertLayer::blob_offset (pack.hpp:53-55): offset + (has_per_expert ? expert_off[e] : e * blob_bytes).
uint64_t blood_expert_blob_offset(uint64_t offset, bool has_per_expert, uint64_t expert_off_e, int64_t e, uint64_t blob_bytes);
/// ExpertLayer::blob_size (pack.hpp:52): has_per_expert ? expert_bytes[e] : blob_bytes.
uint64_t blood_expert_blob_size(bool has_per_expert, uint64_t expert_bytes_e, uint64_t blob_bytes);
/// ExpertLayer::gu_type_of (pack.hpp:50): has_per_expert ? expert_gu_type[e] : gu_type.
int blood_expert_gu_type(bool has_per_expert, int64_t expert_gu_type_e, int64_t gu_type);
/// ExpertLayer::d_type_of (pack.hpp:51): has_per_expert ? expert_d_type[e] : d_type.
int blood_expert_d_type(bool has_per_expert, int64_t expert_d_type_e, int64_t d_type);
/// The Engram table bytes: row_bytes(144) * rows (EngramInfo).
uint64_t blood_engram_table_bytes(uint64_t row_bytes, uint64_t rows);
/// is_router_weight (pack.hpp:98-101): the name ends with "ffn_gate_inp.weight".
bool blood_is_router_weight(const std::string& name);

}  // namespace basalt::core::mf5
