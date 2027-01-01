#pragma once
// M319: the qwen4exp prompt path's loan chunk sizing in pure Blood (blood_m193.dll m319_loan_chunk_host), consumed by
// the stock loans.cpp request_chunk under BLOOD_M319_LOAN_CHUNK_HOST=1. Blood is the decision-maker for the prompt
// path's chunk request sizing -- one card's chunk request rounded up to the 256-token grid the prompt path works on,
// capped at max_chunk, with the int64 overflow guard. The loans cluster's cache_slots_for / lend_slots / plan_lend
// stay stock (they read the expert cache slot layout -- TK's territory, avoided here); M292 (record control state)
// is untouched (OFF both arms). Typed fallback: a missing DLL / a Blood error / a typed unsupported falls back to the
// stock request_chunk (safe). The real caller is load/prefill.cpp:42 (request_sized = serve_loans::request_chunk) +
// :50 (request_chunk(n_batched, 1024)).
#include <cstdint>
#include <string>

namespace basalt::core::m319 {

/// True when BLOOD_M319_LOAN_CHUNK_HOST=1. Default off keeps the stock request_chunk.
bool blood_m319_enabled();

/// The typed run status of the last m319_loan_chunk_host call (M281 pattern): Ok on a clean Blood result;
/// DllFail / BloodErr / Truncated / Exc / Unsupported mean "fall back to stock". Unsupported (rc = 2) is the typed
/// fallback for a decision the Blood cannot make exactly -- it falls back to stock and, unlike Ok, is NOT counted as
/// success by call_count.
enum class M319Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported };
M319Status last_status();
uint64_t call_count();

/// request_chunk (loans.cpp:38-44): tokens <= 0 || max_chunk <= 0 -> 0; else rounded = tokens > INT64_MAX - 255
/// ? tokens : ((tokens + 255) / 256) * 256 (round up to the 256-token grid, int64-overflow-guarded); chunk =
/// min(max_chunk, rounded). Returns the Blood chunk; on DllFail / BloodErr / Truncated / Exc / Unsupported returns 0
/// (the consumer checks last_status() == Ok to decide whether to use it or fall back to stock).
int64_t blood_request_chunk(int64_t tokens, int64_t max_chunk);

}  // namespace basalt::core::m319