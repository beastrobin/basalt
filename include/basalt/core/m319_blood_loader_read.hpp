// M319: Blood-backed Loader file-cache read trajectory (read_staged / read_direct). The pure-integer host
// state of the Loader's synchronous shard reads (src/core/loader.cpp read_staged :565-582 and read_direct
// :585-601): the unbuffered (direct) read with its short-read retry, the alignment of the staged span, the
// buffered (file-cache) fallback for the remainder, and the bytes-read-through-the-cache counter. Distinct
// from M318 (FileReads::read_direct, the expert-tier blobs read asynchronously through platform::DirectFile)
// and from m210 / m213 / m216 (the load plan, the task plan and the worker dispatch).
//
// Opt-in: BLOOD_M319_LOADER_READ=1 (compile macro AND runtime env, both exactly 1; default dark). A Blood
// error, a native trap inside the DLL, or a missing DLL fails closed to the stock read_staged / read_direct.
// The v2 loader is synchronized, typed, app-directory scoped and registers Blood threads.
#pragma once

#include <cstdint>

namespace basalt::core::m319_loader {

// One read's resolved trajectory. mode 0 = read_staged (aligned buffer), mode 1 = read_direct (into dst).
enum class Status { Ok, Disabled, Unsupported, DllFail, ThreadFail, Trap, BloodErr, BadPlan, Exc };
Status last_status();

struct ReadTraj {
    bool ok = false;
    uint64_t code = 0;
    uint64_t a0 = 0;               // the direct read's aligned start (read_staged) or pos (read_direct)
    uint64_t a1 = 0;               // the direct read's end (round_up(pos+n) for read_staged, pos+n for read_direct)
    uint64_t need = 0;             // bytes the direct read must cover (pos+n-a0 for read_staged, n for read_direct)
    uint64_t direct_complete = 0;  // 1: the direct read covered the whole span
    uint64_t fallback_file_off = 0;  // the buffered fallback's file offset (pos for read_staged, pos+done for read_direct)
    uint64_t fallback_len = 0;       // the buffered fallback's byte count (n for read_staged, n-done for read_direct)
    uint64_t fallback_dst_off = 0;   // the buffered fallback's destination offset (0 for read_staged, done for read_direct)
    uint64_t counter_delta = 0;      // bytes to add to the through-the-cache counter (n or n-done)
    uint64_t return_off = 0;         // read_staged: the buffer offset of the result (pos-a0 when direct complete, else 0)
    uint64_t success = 0;            // 1: the read resolves (direct complete or a buffered fallback); 0: no fd covered it
};

// Resolve one read's trajectory given the direct read's outcome (direct_got bytes).
bool loader_read_resolve(uint64_t pos, uint64_t n, uint64_t k_align, bool has_direct, bool has_buffered,
                         uint64_t mode, uint64_t direct_got, ReadTraj& t);

// Runtime opt-in gate: reads BLOOD_M319_LOADER_READ on every call (not a one-shot static).
bool blood_enabled();

// Success-only counter: incremented only when the Blood trajectory was consumed (ok).
std::uint64_t m319_calls();

}  // namespace basalt::core::m319_loader
