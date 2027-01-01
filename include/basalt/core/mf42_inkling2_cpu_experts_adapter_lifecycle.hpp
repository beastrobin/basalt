#pragma once
// MF42: the Inkling2 host lifecycle scheduling / adapter / metadata operations in pure Blood (blood_m193.dll
// mf42_inkling2_cpu_experts_adapter_lifecycle), consumed by the stock inkling2 adapter.cpp (reads_beside) + cpu_experts.cpp
// (CpuExperts::make geometry validate, CpuExperts::make expert format validate, CpuExperts::leave, CpuExperts::run
// max_peer_rows, CpuExperts::run peer kind, CpuExperts::serve take_rows) under
// BLOOD_MF42_INKLING2_CPU_EXPERTS_ADAPTER_LIFECYCLE=1. Blood is the decision-maker for the Inkling2 host lifecycle scheduling /
// adapter / metadata operations (BEYOND MF10's Inkling2 session memory planning (memory_plan.cpp layer dense bytes / split
// visit kv / layer split's share / experts' total bytes), MF16's Inkling2 session_state, MF17's Inkling2 session_decode /
// session_forward / session_prompt (decode window validate / decode window chunks / lookups increment)). The host lifecycle
// scheduling / adapter / metadata operations (the adapter reads_beside, the CpuExperts::make geometry validate, the
// CpuExperts::make expert format validate, the CpuExperts::leave, the CpuExperts::run max_peer_rows, the CpuExperts::run peer
// kind, the CpuExperts::serve take_rows); C keeps the actual device launches / OS IO (the cudaStreamCreate / the
// cudaHostAlloc / the cudaEventCreate / the moe_cpu_rows / the moe_cpu_ring / the moe_cpu_merge / the ExpertPool / the
// PeerExperts / the bell / the gate / the native_fmt / the native_expert_layout). This is the Inkling2 host lifecycle
// scheduling / adapter / metadata (BEYOND MF10 / MF16 / MF17). Pure Blood output actually consumed (the blood result is
// used when Ok; else stock). Independent CPU stock and legal sentinel + mixed enabled failures actual macro-on/off compile.
// Source provenance comment omitted.
// BLOOD_MF42_INKLING2_CPU_EXPERTS_ADAPTER_LIFECYCLE ON + runtime env OFF keeps the full stock formula; a missing DLL or a
// Blood error falls back to stock (safe).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf42 {

/// True when BLOOD_MF42_INKLING2_CPU_EXPERTS_ADAPTER_LIFECYCLE=1. Default off keeps the stock Inkling2 host lifecycle
/// scheduling / adapter / metadata operations.
bool blood_mf42_enabled();

/// The typed run status of the last mf42_inkling2_cpu_experts_adapter_lifecycle call (M281 pattern): Ok on a clean Blood
/// result; DllFail / BloodErr / Truncated / Exc / Unsupported mean "fall back to stock". Unsupported (rc = 2) is the typed
/// fallback for a decision the Blood cannot make exactly -- it falls back to stock and, unlike Ok, is NOT counted as
/// success by call_count.
enum class Mf42Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported };
Mf42Status last_status();
uint64_t call_count();

/// adapter.cpp:64 reads_beside: gpu_mode all whitespace -> 1 (reads_beside); else 0 (the adapter reads_beside: on two cards
/// (a gpu-mode) a prompt reads alone).
uint64_t blood_reads_beside(uint64_t gpu_mode_all_ws);

/// cpu_experts.cpp:264 CpuExperts::make geometry validate: n_embd != kWidth || n_layers > 64 || n_used * kBatchRows >
/// kMaxPairs -> 1 (fail, "the CPU experts do not fit this geometry"); else 0 (pass) (kWidth = 2304, kBatchRows = 320,
/// kMaxPairs = 8 * kBatchRows = 2560).
uint64_t blood_cpu_experts_geometry_validate(uint64_t n_embd, uint64_t kWidth, uint64_t n_layers, uint64_t n_used,
                                             uint64_t kBatchRows, uint64_t kMaxPairs);

/// cpu_experts.cpp:276-284 CpuExperts::make expert format validate: q2_native || f_bytes > blob_bytes -> 1 (fail); else 0
/// (pass) (the Q2_0 gate/up experts have no softcapped CPU rows; an expert's CPU form is larger than its blob).
uint64_t blood_cpu_experts_expert_format_validate(uint64_t q2_native, uint64_t f_bytes, uint64_t blob_bytes);

/// cpu_experts.cpp:359-363 CpuExperts::leave: gate_leave && !released -> 1 (ok); else 0 (the bell's abort word too: a merge
/// the abort released was let go through that word).
uint64_t blood_cpu_experts_leave(uint64_t gate_leave, uint64_t released);

/// cpu_experts.cpp:144 CpuExperts::run max_peer_rows: k > 0 ? max(1, kPeerCap / k) : 1 (kPeerCap = cpu::MAXT * 16 = 128).
uint64_t blood_cpu_experts_max_peer_rows(int64_t k, uint64_t kPeerCap);

/// cpu_experts.cpp:151 CpuExperts::run peer kind: e >= 0 && e < n_expert && peer_serves -> 2 (the second card); else 0 (a
/// pair's computer).
uint64_t blood_cpu_experts_peer_kind(int64_t e, int64_t n_expert, uint64_t peer_serves);

/// cpu_experts.cpp:205-213 CpuExperts::serve take_rows: !raised || raised == taken -> 0 (false, no new rows); else 1 (true,
/// new rows) (the latest publication, once new).
uint64_t blood_cpu_experts_take_rows(uint64_t raised, uint64_t taken);

}  // namespace basalt::core::mf42
