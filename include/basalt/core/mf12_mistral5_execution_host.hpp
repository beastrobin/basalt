#pragma once
// MF12: the Mistral 5 per-model execution host (the pass plan + the session state / continuation / cache
// lifecycle) in pure Blood (blood_m193.dll mf12_mistral5_execution_host), consumed by the stock mistral5
// pass_plan.hpp (pass_chunks, prompt_chunk_from, room_chunks, prompt_peer_resident, prompt_need,
// prompt_room_shortfall) under BLOOD_MF12_MISTRAL5_EXECUTION_HOST=1. Blood is the decision-maker for the Mistral 5
// pass plan -- the chunks of a pass over `rows` rows, the chunk-from threshold, the full-width chunks a pass's
// streams can hold, whether a peer placement holds enough for the longer windows, the bytes above the floor to ask
// of the tier for a prompt, and the device-byte shortfall for opening prompt work buffers + one contiguous staging
// block after reserving new KV backing; C keeps the GPU kernel / launch and the OS IO. This is the Mistral 5
// per-model execution host (the pass plan + the session state / continuation / cache lifecycle), a large block of
// actual state control (not fragmented formulas); MF1 did the Mistral 5 pack geometry + slot lifecycle, this is
// the unmigrated real per-model execution host (the pass plan). Compile macro
// BLOOD_MF12_MISTRAL5_EXECUTION_HOST ON + runtime env OFF keeps the full stock formula; a missing DLL or a Blood
// error falls back to stock (safe).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::mf12 {

/// True when BLOOD_MF12_MISTRAL5_EXECUTION_HOST=1. Default off keeps the stock mistral5 pass plan.
bool blood_mf12_enabled();

/// The typed run status of the last mf12_mistral5_execution_host call (M281 pattern): Ok on a clean Blood
/// result; DllFail / BloodErr / Truncated / Exc / Unsupported mean "fall back to stock". Unsupported (rc = 2) is
/// the typed fallback for a decision the Blood cannot make exactly -- it falls back to stock and, unlike Ok, is
/// NOT counted as success by call_count.
enum class Mf12Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported };
Mf12Status last_status();
uint64_t call_count();

/// pass_chunks (pass_plan.hpp:42-49): the chunks of a pass over `rows` rows, `chunk` rows each.
int blood_pass_chunks(int rows, int chunk, int cap, int tail_rows, int window_rows);
/// prompt_chunk_from (pass_plan.hpp:26-29): tensor_resident ? 2 * window_rows : peer_windows ? 1024 : 320.
int blood_prompt_chunk_from(bool tensor_resident, bool peer_windows, int window_rows);
/// room_chunks (pass_plan.hpp:33-37): the full-width chunks a pass's streams can hold.
int blood_room_chunks(uint64_t free, uint64_t held, uint64_t stream, int chunks, int most);
/// prompt_peer_resident (pass_plan.hpp:19-23): whether a peer placement holds enough on the cards for the longer
/// windows (experts > 0 && layer_experts > 0 && gpu_slots * 100 >= experts * 75 && peer_homes * 100 >= layer_experts
/// * 25).
bool blood_prompt_peer_resident(int64_t gpu_slots, int64_t experts, int peer_homes, int layer_experts);
/// prompt_need (pass_plan.hpp:113-120): the bytes above the floor to ask of the tier for a prompt.
uint64_t blood_prompt_need(uint64_t own, uint64_t savings, uint64_t extra, uint64_t staging, uint64_t stage_room,
                           uint64_t avail, uint64_t loan, uint64_t floor, bool direct_staging);
/// prompt_room_shortfall (pass_plan.hpp:133-160): the device-byte shortfall for opening prompt work buffers + one
/// contiguous staging block after reserving `kv_grow_bytes` of new KV backing.
uint64_t blood_prompt_room_shortfall(uint64_t own_bytes, uint64_t staging_bytes, uint64_t stage_room,
                                     uint64_t free_above, uint64_t floor, uint64_t ext_bytes, uint64_t arena_bytes,
                                     uint64_t kv_grow_bytes, bool direct_staging, uint64_t savings);

}  // namespace basalt::core::mf12
