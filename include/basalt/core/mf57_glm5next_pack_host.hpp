#pragma once
// MF57: the GLM5Next pack.cpp host planning in pure Blood (blood_m193.dll mf57_glm5next_pack_host), consumed by the stock
// glm5next pack.cpp (clamp_array, read_expert_layout, read_pool_index, open_pack geometry/expert_gating/mtp_pair) under
// BLOOD_MF57_GLM5NEXT_PACK_HOST=1. Blood is the decision-maker for the GLM5Next pack.cpp host planning (BEYOND MF48's
// GLM5Next model.cpp host metadata). The GLM5Next pack.cpp: the SwiGLU clamp array validate (absent/null -> ok; !is_array
// || count != n -> fail; else ok); the per-line expert layout validate (l < 0 || l >= n_layers -> fail; version >= 7 && up
// not read -> fail; version >= 7 && up != gu -> fail; gu == 0 || d == 0 -> fail fp32; n_expert < 1 -> fail; else ok); the
// per-row pool index validate (kind == 0 -> skip; kind != 2 -> fail not fp32; ne0 <= 0 || off + bytes > section_bytes ->
// fail; else ok); the pool index header validate (version != 3 -> fail; declared != rows -> fail; pool_bytes !=
// section_bytes -> fail; else ok); the geometry validate (n_layers <= 0 || n_embd <= 0 || kinds_size != n_layers -> fail;
// else ok); the expert_gating_func validate (!present || !is_number -> ok absent; num != 2 -> fail; else ok); the mtp
// experts/dense pair validate (experts_empty != dense_empty -> fail; else ok). The stock consumer is src/models/glm5next/
// pack.cpp. Guarded versioned ABI (Mf57To59CheckedAbi from mf57_59_checked_abi.hpp -- same header MF48/MF53/MF54 use), runtime
// default OFF (BLOOD_MF57_GLM5NEXT_PACK_HOST), macro ON/OFF/ZERO, thread registration + both native/Blood traps, bounded
// error 512 bytes, per-mode output 8 bytes. No GPU/real model/production/BF16/CUDA/download/push. Don't duplicate
// MF48 (GLM5Next model.cpp host metadata). Pure Blood output actually consumed (the blood result is used when Ok; else stock).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf57 {

/// True when BLOOD_MF57_GLM5NEXT_PACK_HOST=1. Default off (ZERO) keeps the stock GLM5Next pack.cpp host planning.
bool blood_mf57_enabled();

/// The typed run status of the last mf57_glm5next_pack_host call (guarded versioned ABI): Ok on a clean Blood result;
/// DllFail / BloodErr / Truncated / Exc / Unsupported / Disabled / ThreadFail / Trap / InvalidOutput mean "fall back to
/// stock". thread_local Mf57Status (each thread's last_status is its own).
enum class Mf57Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported, Disabled, ThreadFail, Trap, InvalidOutput, AbiMismatch };
Mf57Status last_status();
uint64_t call_count();

/// pack.cpp:21-31 clamp_array: !j_present || j_null -> 1 (ok, no clamp); !j_is_array || j_count != n -> 0 (fail); else 1 (ok).
int64_t blood_clamp_array_validate(uint64_t j_present, uint64_t j_null, uint64_t j_is_array, uint64_t j_count, uint64_t n);

/// pack.cpp:53-76 read_expert_layout line: l < 0 || l >= n_layers -> 0 (fail); version >= 7 && up not read (up == -1
/// sentinel) -> 0 (fail); version >= 7 && up != gu -> 0 (fail); gu == 0 || d == 0 -> 0 (fail fp32); n_expert < 1 -> 0
/// (fail); else 1 (ok).
int64_t blood_read_expert_layout_line_validate(int64_t l, int64_t n_layers, int64_t version, uint64_t gu, uint64_t d,
                                                uint64_t up, int64_t n_expert);

/// pack.cpp:118-143 read_pool_index row: kind == 0 -> 0 (skip); kind != 2 -> 2 (fail not fp32); ne0 <= 0 || off + bytes >
/// section_bytes -> 2 (fail); else 1 (ok).
int64_t blood_read_pool_index_row_validate(uint64_t kind, int64_t ne0, uint64_t off, uint64_t bytes, uint64_t section_bytes);

/// pack.cpp:145-158 read_pool_index header: version != 3 -> 0 (fail); declared != rows -> 0 (fail); pool_bytes !=
/// section_bytes -> 0 (fail); else 1 (ok).
int64_t blood_read_pool_index_header_validate(int64_t version, int64_t declared, int64_t rows, uint64_t pool_bytes,
                                               uint64_t section_bytes);

/// pack.cpp:254-257 open_pack geometry: n_layers <= 0 || n_embd <= 0 || kinds_size != n_layers -> 0 (fail); else 1 (ok).
int64_t blood_geometry_validate(int64_t n_layers, int64_t n_embd, int64_t kinds_size);

/// pack.cpp:261-265 expert_gating_func: !present || !is_number -> 1 (ok, absent); num != 2 -> 0 (fail); else 1 (ok).
int64_t blood_expert_gating_validate(uint64_t present, uint64_t is_number, int64_t num);

/// pack.cpp:313-318 mtp experts/dense pair: experts_empty != dense_empty -> 0 (fail); else 1 (ok).
int64_t blood_mtp_pair_validate(uint64_t experts_empty, uint64_t dense_empty);

}  // namespace basalt::core::mf57