#pragma once
// MF1: the Mistral5 pack geometry + expert-admission planning in pure Blood (blood_m193.dll
// mf1_mistral5_pack), consumed by the stock mistral5 pack.hpp / places.hpp (free of CUDA) under
// BLOOD_MF1_MISTRAL5_PACK=1. Blood is the decision-maker for the MXFP8 tensor byte size, the
// ExpertTier admission claims / promote cap / per-layer slot weights / admit margin / victim
// half-life, the place index and the geometry layer counts; C keeps the irreplaceable device
// memory, the CUDA streams and the model state. Compile macro BLOOD_MF1_MISTRAL5_PACK ON +
// runtime env OFF keeps the full stock policy; a missing DLL or a Blood error falls back to stock
// (safe), a business-illegal input (e.g. slot_weight layer out of [0,29)) is a Blood result (0),
// not a DllFail.
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf1 {

/// True when BLOOD_MF1_MISTRAL5_PACK=1. Default off keeps the stock mistral5 pack / places policy.
bool blood_mf1_enabled();

/// The typed run status of the last mf1_mistral5_pack call (M281 pattern): Ok on a clean Blood
/// result; DllFail (blood_m193.dll missing / export absent), BloodErr (rc != 0), Truncated (output
/// buffer too short) and Exc (a throwing dispatch) all mean "fall back to stock". A business-illegal
/// input is a clean Ok result (e.g. slot_weight layer out of range -> 0), NOT a DllFail.
enum class Mf1Status { Ok, DllFail, BloodErr, Truncated, Exc };
Mf1Status last_status();
uint64_t call_count();

/// mx8_bytes(rows, K) = rows * (K / 128) * 132 (pack.hpp mx8_bytes).
uint64_t blood_mx8_bytes(int64_t rows, int64_t K);
/// admit_claims(n_rows) = kAdmitUses * ceil(n_rows / kClaimsPerRow).
uint64_t blood_admit_claims(int64_t n_rows);
/// promote_cap(kept_n) = min(kClaimsPerRow * max(kept_n, 1), kPromoteCap).
int64_t blood_promote_cap(int64_t kept_n);
/// slot_weight(layer) -> kLayerSlotWeights[layer] f32 bits; layer out of [0,29) -> 0 (reject).
uint32_t blood_slot_weight(int64_t layer);
/// admit_margin() = kAdmitMargin (2).
int blood_admit_margin();
/// victim_half_life() = kVictimHalfLife (256).
int blood_victim_half_life();
/// place_index(mixer, at) = mixer * At::kCount + at (places.hpp place_of).
int blood_place_index(int64_t mixer, int64_t at);
/// geometry_layer_counts(kinds): the Sdsa (kind==1) / Gdp (kind==2) layer counts (pack.hpp Geometry).
void blood_geometry_layer_counts(const std::vector<int64_t>& kinds, int64_t& sdsa, int64_t& gdp);

}  // namespace basalt::core::mf1
