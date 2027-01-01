#pragma once
// MF31: the Mistral5 prompt host planning in pure Blood (blood_m193.dll mf31_mistral5_prompt_planning), consumed by the
// stock mistral5 prompt.cpp begin's chunk_rows / tail_rows / reserve_bytes / pass_rows + prompt_file_ring.cpp banks_in /
// open validate under BLOOD_MF31_MISTRAL5_PROMPT_PLANNING=1. Blood is the decision-maker for the Mistral5 prompt host
// planning -- the chunk rows (want = min(kMaxChunk, (max(rows, 1) + kMinChunk - 1) / kMinChunk * kMinChunk), the buffers'
// rows in steps of kMinChunk, at most kMaxChunk), the tail rows (tail_rows = shared && !routed && ride > 0 ? (ride +
// kMinChunk - 1) / kMinChunk * kMinChunk : 0), the reserve bytes (reserve_bytes = buffer_bytes(g, context, kHomeChunk) +
// kMargin), the file ring banks in (banks_in = min(room / largest_bytes, kBanks)), the file ring open validate (!host ||
// banks < 1 || host % kAlign != 0 -> err "no aligned banks for the file reads"; else ok) and the pass rows (pass_rows =
// all_on_card ? kMaxChunk : room_rows); C keeps the actual OS file IO / device ops (the cudaHostAlloc / cudaMemcpy /
// cudaEventRecord / cudaEventSynchronize / cudaStreamWaitEvent / the file reads / the page-locked banks / the staging
// copies / the MXFP8 products / the W4A8 / the squared ReLU / the cuBLAS / the gemm / the expert tier / the peer copy).
// This is the Mistral5 prompt host planning (the mistral5 prompt, host prompt planning NOT OS file IO / device ops, AVOID
// MF24's session_prompt.cpp prefill_step and MF26's session_mtp.cpp draft chain). Don't duplicate MF1 (Mistral5 pack
// geometry + slot lifecycle) / MF12 (Mistral5 per-model execution host pass_plan.hpp) / MF24 (Mistral5 actual
// continuation / prefill / decode / session_mtp host control) / MF26 (Mistral5 session_mtp.cpp draft chain host
// sequencing). The Mistral5 pack (Mistral-5-Nano-Preview-MXFP4, local) is read-only metadata (not loaded). No CUDA /
// Source provenance comment omitted.
// ON + runtime env OFF keeps the full stock formula; a missing DLL or a Blood error falls back to stock (safe).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf31 {

/// True when BLOOD_MF31_MISTRAL5_PROMPT_PLANNING=1. Default off keeps the stock Mistral5 prompt host planning.
bool blood_mf31_enabled();

/// The typed run status of the last mf31_mistral5_prompt_planning call (M281 pattern): Ok on a clean Blood result;
/// DllFail / BloodErr / Truncated / Exc / Unsupported mean "fall back to stock". Unsupported (rc = 2) is the typed
/// fallback for a decision the Blood cannot make exactly -- it falls back to stock and, unlike Ok, is NOT counted as
/// success by call_count.
enum class Mf31Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported };
Mf31Status last_status();
uint64_t call_count();

/// prompt.cpp:342 begin's chunk rows: want = min(kMaxChunk, (max(rows, 1) + kMinChunk - 1) / kMinChunk * kMinChunk) (the
/// buffers' rows in steps of kMinChunk, at most kMaxChunk; kMinChunk = 512, kMaxChunk = 16384).
uint64_t blood_prompt_chunk_rows(int64_t rows, uint64_t k_min_chunk, uint64_t k_max_chunk);

/// prompt.cpp:422 the tail rows: tail_rows = shared && !routed && ride > 0 ? (ride + kMinChunk - 1) / kMinChunk *
/// kMinChunk : 0 (the short last chunk's rows, in steps of kMinChunk; kTailRides = 4096).
uint64_t blood_prompt_tail_rows(int64_t ride, uint64_t k_min_chunk, bool shared, bool routed);

/// prompt.cpp:194 reserve_bytes = buffer_bytes(g, context, kHomeChunk) + kMargin (the free device bytes held for at least
/// kHomeChunk rows' buffers and margin; kHomeChunk = 8192, kMargin = 256 << 20 = 268435456).
uint64_t blood_prompt_reserve_bytes(uint64_t buffer_bytes_home, uint64_t k_margin);

/// prompt_file_ring.cpp:10-12 banks_in = min(room / largest_bytes, kBanks) (the banks a prompt pass's file-only experts'
/// reads can use; kBanks = 4).
uint64_t blood_prompt_file_ring_banks_in(uint64_t room, uint64_t largest_bytes, uint64_t k_banks);

/// prompt_file_ring.cpp:14-17 open validate: !host || banks < 1 || host % kAlign != 0 -> err "no aligned banks for the
/// file reads"; else ok (kAlign = 4096).
struct PromptFileRingOpenValidateCheck { bool ok; int error_code; };
PromptFileRingOpenValidateCheck blood_prompt_file_ring_open_validate(bool host_null, int64_t banks, uint64_t host_align_mod);

/// prompt.cpp:316 pass_rows = all_on_card ? kMaxChunk : room_rows (the rows worth handing over in one call: a pass of
/// full chunks; kMaxChunk = 16384).
uint64_t blood_prompt_pass_rows(bool all_on_card, int64_t room_rows, uint64_t k_max_chunk);

}  // namespace basalt::core::mf31
