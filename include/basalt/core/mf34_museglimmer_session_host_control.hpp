#pragma once
// MF34: the Muse Glimmer session.cpp host control decisions in pure Blood (blood_m193.dll
// mf34_museglimmer_session_host_control), consumed by the stock museglimmer session.cpp (lay_shared, lay_own,
// attach_bytes, Shared::init, Session::init) under BLOOD_MF34_MUSEGLIMMER_SESSION_HOST_CONTROL=1. Blood is the
// decision-maker for the Muse Glimmer session.cpp host control (the forward scratch its sessions share, the session's own
// buffers, attach_bytes, later_card_bytes, Shared::init, Session::init, make_session; BEYOND MF14's session_state.cpp
// (running_bytes / disk_identity_extra / running_state / cells_bytes / reusable_prefix / mode 5), MF22's session_decode /
// session_forward / session_prompt, MF30's split host routing). The host control decisions (the lay_shared QG, the
// lay_shared reuse, the lay_shared B, the lay_own lp bytes, the attach slots, the Shared::init alias, the Session::init
// pipe_ev); C keeps the actual device launches / OS IO (the cudaMalloc / cudaFree / cudaStreamCreate / cudaEventCreate /
// cudaMemset / the pool cells / the caches / the prompt path / the drafter rings / the pinned staging / the logits). This
// is the Muse Glimmer session.cpp host control (the museglimmer session, BEYOND MF14 / MF22 / MF30). Actual consumer with
// real returned values (the blood result is used when Ok; else stock). CPU differential + fallback. No overlap CP video,
// Source provenance comment omitted.
// BLOOD_MF34_MUSEGLIMMER_SESSION_HOST_CONTROL ON + runtime env OFF keeps the full stock formula; a missing DLL or a Blood
// error falls back to stock (safe).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf34 {

/// True when BLOOD_MF34_MUSEGLIMMER_SESSION_HOST_CONTROL=1. Default off keeps the stock Muse Glimmer session host control.
bool blood_mf34_enabled();

/// The typed run status of the last mf34_museglimmer_session_host_control call (M281 pattern): Ok on a clean Blood result;
/// DllFail / BloodErr / Truncated / Exc / Unsupported mean "fall back to stock". Unsupported (rc = 2) is the typed
/// fallback for a decision the Blood cannot make exactly -- it falls back to stock and, unlike Ok, is NOT counted as
/// success by call_count.
enum class Mf34Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported };
Mf34Status last_status();
uint64_t call_count();

/// session.cpp:28 lay_shared QG: QG = 2 * (n_head * hd) + 2 * n_kv * hd (the shared scratch qg dims; the query-group
/// width: the q head dim x2 (the q and the q_norm) + the kv head dim x2 (the k and v)).
uint64_t blood_lay_shared_QG(uint64_t n_head, uint64_t hd, uint64_t n_kv);

/// session.cpp:43 lay_shared reuse: reuse = text_split && sessions == 1 && R > kRows && R * vocab_rows <= kChunk * E (a
/// lone text split keeps its prompt buffers resident; kChunk = 4096).
uint64_t blood_lay_shared_reuse(bool text_split, uint64_t sessions, uint64_t R, uint64_t kRows, uint64_t vocab_rows,
                                uint64_t kChunk, uint64_t E);

/// session.cpp:45 lay_shared B: B = main ? (blog ? R : kRows) : 0 (the drafter block's rows; blog = main && sessions > 1).
uint64_t blood_lay_shared_B(bool main, bool blog, uint64_t R, uint64_t kRows);

/// session.cpp:99 lay_own lp bytes: lp_bytes = (row_logprobs_scratch_floats(rows, n_vocab) + rows * kLogprobStride) * 4,
/// where row_logprobs_scratch_floats(rows, n_vocab) = rows * row_logprobs_chunks(n_vocab) * (4 + 2 * kLogprobMaxTop),
/// row_logprobs_chunks(n_vocab) = (n_vocab + kLogprobChunk - 1) / kLogprobChunk (kLogprobChunk = 2048, kLogprobMaxTop =
/// 64, kLogprobStride = 130).
uint64_t blood_lay_own_lp_bytes(uint64_t rows, uint64_t n_vocab);

/// session.cpp:123 attach slots: slots = kv_stage_slots >= 0 ? kv_stage_slots : (kv_host_vmm && sessions > 1 ? 1 : 0) (the
/// kv stage slots for attach_bytes).
uint64_t blood_attach_slots(int64_t kv_stage_slots, bool kv_host_vmm, uint64_t sessions);

/// session.cpp:170-171 Shared::init alias: alias = main && kv_alias_prompt; alloc_slots = alias ? 0 : n_slots.
struct SharedInitAliasCheck { bool alias; uint64_t alloc_slots; };
SharedInitAliasCheck blood_shared_init_alias(bool main, bool kv_alias_prompt, uint64_t n_slots);

/// session.cpp:341-342 Session::init pipe_ev: pipe_ev = cards == 2 && device_of(0) != device_of(1) && sessions > 1.
uint64_t blood_session_init_pipe_ev(uint64_t cards, bool device_neq, uint64_t sessions);

}  // namespace basalt::core::mf34
