// M320: Blood-backed Loader file open + handle-cache + ownership lifecycle. The pure-integer host state of
// the Loader's file-handle open / cache / ownership (src/core/loader.cpp Loader::Impl::open :483-506,
// unbuffered() :532 and the close :386): which descriptor backs each role, who owns the buffered
// descriptor, whether an open failed outright, and whether the whole load stayed unbuffered. Distinct from
// M319 (the read_staged / read_direct read trajectory over the already-open descriptors), from M318
// (FileReads::read_direct, the expert-tier blobs read asynchronously through platform::DirectFile) and from
// m210 / m213 / m216 (the load plan, the task plan and the worker dispatch).
//
// Opt-in: BLOOD_M320_LOADER_FILE_OPEN=1 (compile macro AND runtime env, both exactly 1; default dark). A
// Blood error, a native trap inside the DLL, or a missing DLL fails closed to the stock open. The v2 loader
// is synchronized, typed, app-directory scoped and registers Blood threads.
#pragma once

#include <cstdint>

namespace basalt::core::m320 {

enum class Status { Ok, Disabled, Unsupported, DllFail, ThreadFail, Trap, BloodErr, BadPlan, Exc };
Status last_status();

// One open's resolved decision. buffered_is_caller_fd: the buffered role is the caller's descriptor (the
// Loader does not close it). owns_buffered: the Loader opened (and must close) the buffered descriptor.
// both_failed: neither role got a descriptor. open_ok: the open resolved. all_direct_broken: a descriptor
// is not unbuffered (all_direct = false). cache_hit: the files map already had this mode_key (nothing opened).
struct OpenPlan {
    bool ok = false;
    uint64_t code = 0;
    uint64_t buffered_is_caller_fd = 0;
    uint64_t owns_buffered = 0;
    uint64_t both_failed = 0;
    uint64_t open_ok = 0;
    uint64_t all_direct_broken = 0;
    uint64_t cache_hit = 0;
};

// Resolve one open's decision given the actual descriptor results (direct_fd_ok / buffered_fd_ok: the
// open_unbuffered / open_fd_utf8 / caller-fd results, >= 0).
bool loader_file_open_plan(bool has_fd, bool allow_direct, bool cached, bool direct_fd_ok,
                           bool buffered_fd_ok, OpenPlan& p);

// Runtime opt-in gate: reads BLOOD_M320_LOADER_FILE_OPEN on every call (not a one-shot static).
bool blood_enabled();

// Success-only counter: incremented only when the Blood plan was consumed (ok).
std::uint64_t m320_calls();

}  // namespace basalt::core::m320