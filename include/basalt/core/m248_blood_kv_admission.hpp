#pragma once
// M248: the request KV admission policy in pure Blood (blood_m193.dll m248_kv_admission), consumed
// by the stock serve admission sites - kv.cpp's shrink floor, prompt_read.cpp's cold-read preempt +
// shortfall, slots.cpp's growth floor now/after - under BLOOD_M248_KV_ADMISSION=1. Blood decides
// how far a request's KV read may take the expert cache down (the admission floor slots), whether a
// cold prompt preempts (parks) the idle conversations ahead of the read, and the preempt shortfall
// the read then asks for. C keeps the irreplaceable GPU side (the VMM cell mapping, the cache
// shrink, the room computation, the mapped/full byte bookkeeping). The decisions mirror the stock
// inline admission.hpp control flow exactly (the m248 parity battery proves it).
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::m248 {

/// M297: the typed dispatch status. The consumer (the serve/admission.hpp helpers) gates on Ok and
/// falls back to the EXACT stock decision on any infra failure (missing DLL / Blood error /
/// truncated output / exception) - never a bare default that silently differs from stock.
enum class M248Status { Ok, DllFail, BloodErr, Truncated, Exc, Unsupported, ThreadFail, Trap };
M248Status last_status();

/// True when BLOOD_M248_KV_ADMISSION=1. Default off keeps the stock inline admission decisions.
bool blood_kv_admission_enabled();

/// The admission floor slots: the cache floor a read of `new_cells` (from which `read_cells`) keeps
/// when `peers` other slots hold cells (the stock admission_floor_slots decision: peers > 0 &&
/// new_cells >= read_cells ? max(floor, split_floor) : floor).
int64_t blood_admission_floor(int64_t floor, int64_t split_floor, int64_t new_cells, int64_t read_cells,
                              int64_t peers);

/// Whether a cold prompt preempts (parks) the idle conversations ahead of the read (the stock
/// prompt_preempt_needed decision: the narrower-chunk / below-floor / cache-halved conditions).
bool blood_prompt_preempt(int64_t prompt_tokens, int64_t short_read, int64_t read_cells,
                          int64_t add_bytes, int64_t room_bytes, int64_t live_slots,
                          int64_t slots_after, int64_t slots_best, int64_t floor_slots,
                          int64_t want_chunk, int64_t chunk_after);

/// The preempt shortfall the read then asks for: add over the free room (add > max(0, room)), or
/// the full-vs-mapped gap (max(1, full_b - mapped)).
uint64_t blood_preempt_shortfall(int64_t add_bytes, int64_t room_bytes, uint64_t full_b, uint64_t mapped);

/// How many times the Blood admission policy ran (SUCCESS-ONLY: a DllFail / BloodErr / Truncated /
/// Exc / Unsupported / ThreadFail / Trap dispatch is not counted - M297).
uint64_t call_count();

/// M323: per-call-site diagnostics - which admission dispatch actually ran, and why the stock guards
/// skipped the Blood path on a real run (the m248=0 root-cause trace). floor/preempt/shortfall count
/// the Blood dispatches that ran (each Ok call of admission_floor_slots_blood / prompt_preempt_needed_blood
/// / preempt_shortfall_blood); the skip_* count the stock guard that short-circuited a site BEFORE any
/// Blood call, so a real run's m248=0 is explained precisely (unexercised workload vs missing consumer
/// vs DLL trap). The three real call sites: kv.cpp's shrink floor (needs a segmented cache + shrink
/// pressure), prompt_read.cpp's cold-read preempt + shortfall (needs kv_floor > 0 AND a segmented cache
/// AND idle/batch peers holding KV), slots.cpp's growth floor now/after (needs kv_floor > 0 AND the
/// serve preempt_for room pressure).
struct M248Diag {
    // --- the THREE real call sites' scheduler entries (report astra-m248-final §2: distinguish the
    // actual scheduler entry count from the wrapper reached). The m170cb bridge lane (per-slot
    // prefill_chunk + tb_loop) BYPASSES the stock serve session_pool admission, so prompt_preempt_wanted
    // (session_pool.cpp:535/592) and preempt_for (session_pool.cpp:479 -> kv_fits_after) are NOT in the
    // m170cb path: the only reachable site there is the kv.cpp:693 shrink floor via the Engine KV regrow
    // (slots.cpp:334 kv_fit_side shrink=true).
    uint64_t kv_fit_side_entries = 0;    // kv.cpp:693 shrink floor site reached (Engine KV regrow, slots.cpp:334)
    uint64_t preempt_room_entries = 0;   // slot_preempt_room_wanted reached (prompt_read.cpp:334; via session_pool prompt_preempt_wanted)
    uint64_t kv_fits_after_entries = 0;  // slot_kv_fits_after reached (slots.cpp:482; via session_pool preempt_for)
    // --- the wrapper reached + enabled + mode dispatch (on the dispatch thread).
    uint64_t wrapper_floor = 0;          // blood_admission_floor reached
    uint64_t wrapper_preempt = 0;        // blood_prompt_preempt reached
    uint64_t wrapper_shortfall = 0;      // blood_preempt_shortfall reached
    uint64_t enabled_true = 0;           // blood_kv_admission_enabled() true at the dispatch
    uint64_t mode0_dispatch = 0;         // mode 0 (floor) dispatch attempts
    uint64_t mode1_dispatch = 0;         // mode 1 (preempt) dispatch attempts
    uint64_t mode2_dispatch = 0;         // mode 2 (shortfall) dispatch attempts
    // --- the typed status breakdown, read on the DISPATCH thread immediately after m248_run (last_status
    // is thread-local, initial Ok - the HTTP query thread cannot infer the worker thread's status).
    uint64_t st_ok = 0; uint64_t st_dllfail = 0; uint64_t st_blooderr = 0; uint64_t st_truncated = 0;
    uint64_t st_exc = 0; uint64_t st_unsupported = 0; uint64_t st_trap = 0; uint64_t st_threadfail = 0;
    // --- the success-only count (M297: each Ok dispatch) + the skip reasons (the stock guard that
    // short-circuited a site before any Blood call).
    uint64_t floor_calls = 0;          // admission_floor_slots_blood ran Ok (kv.cpp shrink + prompt_read + slots.cpp now/after)
    uint64_t preempt_calls = 0;        // prompt_preempt_needed_blood ran Ok
    uint64_t shortfall_calls = 0;      // preempt_shortfall_blood ran Ok
    uint64_t skip_not_segmented = 0;   // the expert cache is not segmented (no --vram-elastic): the site's segmented guard skipped
    uint64_t skip_kv_floor0 = 0;       // kv_floor <= 0 (elastic floor off): the site's floor guard skipped
    uint64_t skip_no_room_pressure = 0; // no room pressure (add <= room / no preempt_for): the shrink / preempt site never reached
    uint64_t skip_no_entry = 0;        // the site's caller never reached it (the m170cb lane bypasses session_pool admission)
};
M248Diag m248_diag();
void m248_note_floor();
void m248_note_preempt();
void m248_note_shortfall();
void m248_note_skip_not_segmented();
void m248_note_skip_kv_floor0();
void m248_note_skip_no_room_pressure();
void m248_note_skip_no_entry();
// M323: the scheduler-entry notes (the three real call sites reached).
void m248_note_kv_fit_side_entry();
void m248_note_preempt_room_entry();
void m248_note_kv_fits_after_entry();
// M323: the wrapper-reach / enabled / mode / status notes (called on the dispatch thread inside the
// blood_admission_floor / blood_prompt_preempt / blood_preempt_shortfall wrappers).
void m248_note_wrapper(int mode, bool enabled);
void m248_note_status(M248Status st);

/// M297: the raw dispatch seam (harness + internal). Runs the DLL export directly on the given
/// in/out buffers; expect_out is the mode's output layout size (out.size() < expect_out ->
/// Truncated). The harness drives a short input (Blood rc=1 -> BloodErr) and a small out buffer
/// (-> Truncated) through here to prove the success-only count + the typed status.
bool m248_run_raw(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err, size_t expect_out = 0);

/// Harness seam: fail=true forces DllFail; fail=false restores normal resolution.
/// The real, thread-safe module resolution remains pinned across this override.
void m248_test_reset_dll(bool fail);

}  // namespace basalt::core::m248