#pragma once
// MF36: the Mistral5 session.cpp host lifecycle decisions in pure Blood (blood_m193.dll
// mf36_mistral5_session_host_lifecycle), consumed by the stock mistral5 session.cpp (q8_bytes, proj_width, lp_floats,
// cell_bytes, slot_bytes, lay_own, lay_batch_drafts) under BLOOD_MF36_MISTRAL5_SESSION_HOST_LIFECYCLE=1. Blood is the
// decision-maker for the Mistral5 session.cpp host lifecycle (the session's forward scratch, its own state, its fixed
// region, its per-position cells, its batch bytes; BEYOND MF12's execution_host pass_plan, MF24's session_decode /
// session_forward / session_prompt / session_mtp, MF26's session_mtp draft chain (draft_rows / draft_batch / draft_chain /
// draft_ready / draft_begin / draft_end), MF31's prompt planning (prompt.cpp chunk / tail / reserve / pass rows +
// prompt_file_ring.cpp banks_in / open validate)). The host lifecycle decisions (the q8_bytes, the proj_width, the
// lp_floats, the cell_bytes, the slot_bytes, the lay_own_h_last, the lay_own_logits); C keeps the actual device launches /
// OS IO (the cudaMalloc / cudaFree / cudaStreamCreate / cudaEventCreate / the bump allocator / the ExpertBufs / the
// NativeExpertLayout / the prompt path / the batch scratch / the row tables). This is the Mistral5 session host lifecycle
// (the mistral5 session, BEYOND MF12 / MF24 / MF26 / MF31). Pure Blood actual decision consumption (the blood result is
// used when Ok; else stock). Varied stub, independent stock differential incl error / fallback / overflow, actual macro-on
// Source provenance comment omitted.
// rewrite CUDA kernels. Compile macro BLOOD_MF36_MISTRAL5_SESSION_HOST_LIFECYCLE ON + runtime env OFF keeps the full stock
// formula; a missing DLL or a Blood error falls back to stock (safe).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf36 {

/// True when BLOOD_MF36_MISTRAL5_SESSION_HOST_LIFECYCLE=1. Default off keeps the stock Mistral5 session host lifecycle.
bool blood_mf36_enabled();

/// The typed run status of the last mf36_mistral5_session_host_lifecycle call (M281 pattern): Ok on a clean Blood result;
/// DllFail / BloodErr / Truncated / Exc / Unsupported mean "fall back to stock". Unsupported (rc = 2) is the typed
/// fallback for a decision the Blood cannot make exactly -- it falls back to stock and, unlike Ok, is NOT counted as
/// success by call_count.
enum class Mf36Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported };
Mf36Status last_status();
uint64_t call_count();

/// session.cpp:24 q8_bytes: rows * (K / 32) * 36 (the q8 bytes: rows rows, K columns, 32 columns per q8 block, 36 bytes
/// per block (the 32 quantized + the 4 scales)).
uint64_t blood_q8_bytes(uint64_t rows, uint64_t K);

/// session.cpp:26-29 proj_width: max(gdp.conv_cols() + gdp.out_cols(), n_head * head_dim + 2 * head_dim, 2 * n_embd) (the
/// MTP block's concatenated input too).
int64_t blood_proj_width(int64_t conv_cols, int64_t out_cols, int64_t n_head, int64_t head_dim, int64_t n_embd);

/// session.cpp:206-208 lp_floats: row_logprobs_scratch_floats(rows, n_vocab) + rows * kLogprobStride, where
/// row_logprobs_scratch_floats(rows, n_vocab) = rows * row_logprobs_chunks(n_vocab) * (4 + 2 * kLogprobMaxTop),
/// row_logprobs_chunks(n_vocab) = (n_vocab + kLogprobChunk - 1) / kLogprobChunk (kLogprobChunk = 2048, kLogprobMaxTop =
/// 64, kLogprobStride = 130).
uint64_t blood_lp_floats(uint64_t rows, uint64_t n_vocab);

/// session.cpp:229-233 cell_bytes: sum of (b + 15) / 16 * 16 over cell_sizes (per sdsa layer {kv_row_bytes, kIdxRowBytes};
/// if mtp {kv_row_bytes(Bf16), kIdxRowBytes}) -- a session's per-position cells, side by side in one range of its KV pool,
/// each 16-byte aligned.
uint64_t blood_cell_bytes(uint64_t sdsa_layers, uint64_t kv_row_bytes, uint64_t kIdxRowBytes, bool mtp,
                          uint64_t kv_row_bytes_bf16);

/// session.cpp:235-237 slot_bytes: fixed_bytes(g, mtp, rows) + (64 << 20) (and its windows' graphs; the 64 MiB is the
/// windows' graphs).
uint64_t blood_slot_bytes(uint64_t fixed_bytes_val);

/// session.cpp:160 lay_own_h_last: (rows + 1) * n_embd (the previous state followed by the window, contiguous for MTP
/// history).
uint64_t blood_lay_own_h_last(uint64_t rows, uint64_t n_embd);

/// session.cpp:159 lay_own_logits: rows * n_vocab (the session's own state's window logits).
uint64_t blood_lay_own_logits(uint64_t rows, uint64_t n_vocab);

}  // namespace basalt::core::mf36
