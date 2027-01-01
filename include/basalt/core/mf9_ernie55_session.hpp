#pragma once
// MF9: the ERNIE-5.5 session cache / context planning in pure Blood (blood_m193.dll mf9_ernie55_session),
// consumed by the stock ernie55 context_policy.hpp (dsa_bytes_per_position, bytes_per_position, dsa_base_positions,
// startup_positions, startup_kv_bytes, plan_context) + session.cpp under BLOOD_MF9_ERNIE55_SESSION=1. Blood is the
// decision-maker for the ERNIE-5.5-Flash cache planning -- the DSA bytes per position (the elastic MLA-DSA KV +
// indexer-K), the bytes per context position across all HCA + MLA-DSA layers, the positions each session backs at
// start (the elastic base), the startup positions (the bases or the --kv-pool floor), the startup KV bytes (the
// fixed HCA compressed rows + the elastic MLA-DSA caches), and the context plan; C keeps the device memory, the
// CUDA streams and the model state. This is the ERNIE-5.5 session/cache/lifecycle/geometry module (the cache
// sizing + the context plan), not covered by M265 (DeepSeek v4) and not the tier rules. ERNIE-5.5 has no local
// pack yet (the user is downloading it via Xunlei; download incomplete -> not opened / loaded), so this is
// verified on CPU with a synthetic geometry / fixture only -- GPU unverified. Compile macro
// BLOOD_MF9_ERNIE55_SESSION ON + runtime env OFF keeps the full stock formula; a missing DLL or a Blood error falls
// back to stock (safe).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf9 {

/// True when BLOOD_MF9_ERNIE55_SESSION=1. Default off keeps the stock ernie55 cache / context planning.
bool blood_mf9_enabled();

/// The typed run status of the last mf9_ernie55_session call (M281 pattern): Ok on a clean Blood result;
/// DllFail / BloodErr / Truncated / Exc / Unsupported mean "fall back to stock". Unsupported (rc = 2) is the
/// typed fallback for a decision the Blood cannot make exactly -- it falls back to stock and, unlike Ok, is NOT
/// counted as success by call_count.
enum class Mf9Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported };
Mf9Status last_status();
uint64_t call_count();

/// The context plan (context_policy.hpp:76-80 Plan): {context, kv_bytes, error} (error 0 ok, 1 asked out of range,
/// 2 kv_bytes > free_vram / 2).
struct PlanContext { int64_t context = 0; uint64_t kv_bytes = 0; int error = 0; };

/// dsa_bytes_per_position (context_policy.hpp:23-26): n_dsa * (dsa_row_bytes(fp8, kv_lora, rope) + idx_row_bytes(fp8, idx_dim)).
uint64_t blood_dsa_bytes_per_position(int64_t n_dsa, int64_t mla_kv_lora, int64_t mla_rope, int64_t idx_dim, bool fp8);
/// bytes_per_position (context_policy.hpp:29-35): hca_per_pos + dsa_bytes_per_position, hca_per_pos = n_hca * ((hca_row
/// + hca_ratio - 1) / hca_ratio), hca_row = hca_row_bytes(fp8, head_dim).
uint64_t blood_bytes_per_position(int64_t n_hca, int64_t n_dsa, int64_t hca_ratio, int64_t hca_head_dim, int64_t mla_kv_lora,
                                  int64_t mla_rope, int64_t idx_dim, bool fp8);
/// dsa_base_positions (context_policy.hpp:39-41): min(asked, sessions > 1 ? kElasticKvBaseBatch : kElasticKvBase).
int64_t blood_dsa_base_positions(int64_t asked, int64_t sessions);
/// startup_positions (context_policy.hpp:45-49): max(max(sessions,1) * dsa_base_positions(asked, sessions), held),
/// held = kv_floor == kKvFloorFull ? whole : min(kv_floor, whole), whole = max(sessions,1) * asked.
int64_t blood_startup_positions(int64_t asked, int64_t sessions, int64_t kv_floor);
/// startup_kv_bytes (context_policy.hpp:53-60): hca_comp + base * dsa_bytes_per_position, hca_comp = n_hca * (asked /
/// max(1, hca_ratio) + 2) * hca_row, base = dsa_base_positions(asked, sessions).
uint64_t blood_startup_kv_bytes(int64_t asked, int64_t n_hca, int64_t n_dsa, int64_t hca_ratio, int64_t hca_head_dim,
                                int64_t mla_kv_lora, int64_t mla_rope, int64_t idx_dim, bool fp8, int64_t sessions);
/// plan_context (context_policy.hpp:82-99): asked < 1024 || asked > max_pos -> error 1; kv_bytes = startup_kv_bytes;
/// free_vram > 0 && kv_bytes > free_vram / 2 -> error 2; else ok.
PlanContext blood_plan_context(int64_t asked, int64_t max_pos, uint64_t free_vram, int64_t n_hca, int64_t n_dsa,
                               int64_t hca_ratio, int64_t hca_head_dim, int64_t mla_kv_lora, int64_t mla_rope,
                               int64_t idx_dim, bool fp8, int64_t sessions);

}  // namespace basalt::core::mf9
