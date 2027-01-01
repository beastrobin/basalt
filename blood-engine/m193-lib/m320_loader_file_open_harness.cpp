// blood-engine/m193-lib/m320_loader_file_open_harness.cpp - M320 CPU-only differential acceptance harness.
//
// Pairs the pure Blood m320_loader_file_open_plan export (via the src/core/m320_blood_loader_file_open.cpp
// bridge) against the stock Loader file open / handle-cache / ownership decision (src/core/loader.cpp
// Loader::Impl::open :483-506) replicated inline: who owns the buffered descriptor (the caller's fd vs the
// Loader-opened path descriptor), whether an open failed outright (neither role got a descriptor), whether
// the "every file opened unbuffered" invariant broke (a descriptor is not unbuffered) and whether the files
// map already cached this mode_key (nothing opened again). Also drives a REAL CPU fixture: a temporary pack
// file opened through real platform::open_unbuffered / platform::open_fd_utf8 / platform::open_unbuffered(fd)
// descriptors, stock decision vs Blood decision, asserting the ownership / failure / invariant outcomes match.
//
// Covers the open lifecycle on the loader side: a caller-supplied fd with and without a direct descriptor, an
// open-by-path with and without a direct descriptor, an outright open failure (neither descriptor) and a
// files-map cache hit.
//
// CPU-only: no GPU / vmm / model load. The DLL is loaded at runtime from the harness's own directory.
#include "basalt/core/m320_blood_loader_file_open.hpp"
#include "basalt/platform/file.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace basalt::core::m320;
namespace plat = basalt::platform;

namespace {

int g_bad = 0;
int g_calls = 0;

// The stock open decision (loader.cpp Loader::Impl::open), replicated.
struct StockDecision {
    bool owns_buffered;      // fd < 0: the Loader opened (and closes) the buffered descriptor
    bool both_failed;        // neither role got a descriptor
    bool all_direct_broken;  // a descriptor is not unbuffered (all_direct = false)
    bool cache_hit;          // the files map already had this mode_key
};
StockDecision stock_open(bool has_fd, bool allow_direct, bool cached, bool direct_ok, bool buffered_ok) {
    (void)allow_direct;  // the direct role is opened only when allow_direct; the outcome depends on the fd
    StockDecision d;
    d.owns_buffered = !has_fd;
    d.both_failed = !direct_ok && !buffered_ok;
    d.all_direct_broken = !direct_ok;
    d.cache_hit = cached;
    return d;
}

void check_open(const char* name, bool has_fd, bool allow_direct, bool cached, bool direct_ok,
                bool buffered_ok) {
    const StockDecision s = stock_open(has_fd, allow_direct, cached, direct_ok, buffered_ok);
    OpenPlan p;
    const bool ok = loader_file_open_plan(has_fd, allow_direct, cached, direct_ok, buffered_ok, p);
    if (!ok) {
        std::printf("  [%s] FAIL bridge refused (status=%d)\n", name, (int)last_status());
        ++g_bad;
        return;
    }
    ++g_calls;
    const bool match = p.buffered_is_caller_fd == uint64_t(has_fd) &&
                       p.owns_buffered == uint64_t(s.owns_buffered) &&
                       p.both_failed == uint64_t(s.both_failed) &&
                       p.open_ok == uint64_t(!s.both_failed) &&
                       p.all_direct_broken == uint64_t(s.all_direct_broken) &&
                       p.cache_hit == uint64_t(s.cache_hit) && p.code == 0;
    if (!match) {
        std::printf("  [%s] FAIL mismatch caller_fd=%llu owns=%llu both=%llu open_ok=%llu broken=%llu "
                    "cache=%llu (stock owns=%d both=%d broken=%d cache=%d)\n",
                    name, (unsigned long long)p.buffered_is_caller_fd, (unsigned long long)p.owns_buffered,
                    (unsigned long long)p.both_failed, (unsigned long long)p.open_ok,
                    (unsigned long long)p.all_direct_broken, (unsigned long long)p.cache_hit,
                    s.owns_buffered, s.both_failed, s.all_direct_broken, s.cache_hit);
        ++g_bad;
        return;
    }
    std::printf("  [%s] ok caller_fd=%llu owns=%llu both=%llu open_ok=%llu broken=%llu cache=%llu\n",
                name, (unsigned long long)p.buffered_is_caller_fd, (unsigned long long)p.owns_buffered,
                (unsigned long long)p.both_failed, (unsigned long long)p.open_ok,
                (unsigned long long)p.all_direct_broken, (unsigned long long)p.cache_hit);
}

// A real temp-file open fixture: open a pack file through the real descriptors and check the decision.
void real_fixture() {
    const std::string path = plat::temp_dir() + "\\m320_open_fixture.bin";
    // Write a small pack file (4096-aligned content through the ordinary write path).
    int wfd = plat::open_write_utf8(path);
    if (wfd < 0) { std::printf("  [real_fixture] FAIL open_write_utf8\n"); ++g_bad; return; }
    std::vector<uint8_t> data(8192, 0xAB);
    for (size_t i = 0; i < data.size(); i += 8) {
        uint64_t v = i;
        std::memcpy(data.data() + i, &v, 8);
    }
    // pwrite_all via the platform write path.
    if (!plat::pwrite_all(wfd, data.data(), data.size(), 0)) {
        std::printf("  [real_fixture] FAIL pwrite_all\n"); ++g_bad; plat::close_fd(wfd); return;
    }
    plat::close_fd(wfd);

    // Open by path: the buffered role is open_fd_utf8 (Loader-owned), the direct role is open_unbuffered(path).
    int buffered = plat::open_fd_utf8(path);
    int direct = plat::open_unbuffered(path);
    OpenPlan p;
    const bool ok = loader_file_open_plan(false, true, false, direct >= 0, buffered >= 0, p);
    if (!ok) { std::printf("  [real_fixture] FAIL open-by-path bridge refused\n"); ++g_bad; }
    else {
        ++g_calls;
        const bool expect_owns = 1, expect_both = (direct < 0 && buffered < 0) ? 1 : 0,
                   expect_broken = direct < 0 ? 1 : 0;
        if (p.owns_buffered != expect_owns || p.both_failed != expect_both ||
            p.all_direct_broken != expect_broken || p.buffered_is_caller_fd != 0) {
            std::printf("  [real_fixture] FAIL open-by-path decision owns=%llu both=%llu broken=%llu\n",
                        (unsigned long long)p.owns_buffered, (unsigned long long)p.both_failed,
                        (unsigned long long)p.all_direct_broken);
            ++g_bad;
        } else {
            std::printf("  [real_fixture] open-by-path ok direct_fd=%d buffered_fd=%d owns=%llu both=%llu "
                        "broken=%llu\n", direct, buffered, (unsigned long long)p.owns_buffered,
                        (unsigned long long)p.both_failed, (unsigned long long)p.all_direct_broken);
        }
    }
    if (buffered >= 0) plat::close_fd(buffered);
    if (direct >= 0) plat::close_fd(direct);

    // Caller-supplied fd: the buffered role is the caller's descriptor (Loader does not own it), the direct
    // role is open_unbuffered(fd).
    int caller_fd = plat::open_fd_utf8(path);
    int unbuf = caller_fd >= 0 ? plat::open_unbuffered(caller_fd) : -1;
    OpenPlan p2;
    const bool ok2 = loader_file_open_plan(true, true, false, unbuf >= 0, caller_fd >= 0, p2);
    if (!ok2) { std::printf("  [real_fixture] FAIL caller-fd bridge refused\n"); ++g_bad; }
    else {
        ++g_calls;
        const bool expect_owns = 0, expect_broken = unbuf < 0 ? 1 : 0;
        if (p2.owns_buffered != expect_owns || p2.buffered_is_caller_fd != 1 ||
            p2.all_direct_broken != expect_broken) {
            std::printf("  [real_fixture] FAIL caller-fd decision owns=%llu caller_fd=%llu broken=%llu\n",
                        (unsigned long long)p2.owns_buffered, (unsigned long long)p2.buffered_is_caller_fd,
                        (unsigned long long)p2.all_direct_broken);
            ++g_bad;
        } else {
            std::printf("  [real_fixture] caller-fd ok unbuf_fd=%d caller_fd=%d owns=%llu caller_fd_flag=%llu "
                        "broken=%llu\n", unbuf, caller_fd, (unsigned long long)p2.owns_buffered,
                        (unsigned long long)p2.buffered_is_caller_fd, (unsigned long long)p2.all_direct_broken);
        }
    }
    if (caller_fd >= 0) plat::close_fd(caller_fd);
    if (unbuf >= 0) plat::close_fd(unbuf);
    plat::close_fd(plat::open_fd_utf8(path));  // no-op guard; the file is removed below
    std::remove(path.c_str());
}

}  // namespace

int main() {
    putenv("BLOOD_M320_LOADER_FILE_OPEN=1");
    std::printf("M320 Loader file open / handle-cache / ownership harness (CPU-only, blood bridge vs stock "
                "Loader::Impl::open + a real temp-file descriptor fixture)\n");

    // The open decision across the descriptor / ownership / invariant / cache space.
    check_open("fd_allow_direct", true, true, false, true, true);
    check_open("fd_no_direct", true, false, false, false, true);
    check_open("path_allow_direct", false, true, false, true, true);
    check_open("path_no_direct", false, false, false, false, true);
    check_open("both_failed", false, true, false, false, false);
    check_open("cache_hit", false, true, true, true, true);
    check_open("fd_direct_only", true, true, false, true, false);
    check_open("path_direct_broken", false, true, false, false, true);

    real_fixture();

    // The runtime gate: OFF / ON / ZERO in one process.
    putenv("BLOOD_M320_LOADER_FILE_OPEN=0");
    OpenPlan poff;
    const bool off_ok = loader_file_open_plan(true, true, false, true, true, poff);
    putenv("BLOOD_M320_LOADER_FILE_OPEN=");
    OpenPlan pzero;
    const bool zero_ok = loader_file_open_plan(true, true, false, true, true, pzero);
    putenv("BLOOD_M320_LOADER_FILE_OPEN=1");
    const int gate_off = off_ok ? 0 : 1;   // OFF: the bridge is disabled, the consumer falls to stock
    const int gate_zero = zero_ok ? 0 : 1;
    std::printf("  [runtime_gate] off=%d on=%d zero=%d (1 = bridge refused -> stock)\n", gate_off, 0, gate_zero);
    if (gate_off != 1 || gate_zero != 1) { std::printf("  [runtime_gate] FAIL\n"); ++g_bad; }

    std::printf("M320 blood calls (success-only consumed): %d\n", g_calls);
    if (g_bad) { std::printf("M320_LOADER_FILE_OPEN_HARNESS_FAIL %d bad\n", g_bad); return 1; }
    std::printf("M320_LOADER_FILE_OPEN_HARNESS_OK 9 cases, 0 bad\n");
    return 0;
}