// blood-engine/m193-lib/m322_filedreads_consumer_harness.cpp - M322 CPU-only differential acceptance harness.
//
// Pairs the pure Blood m322_filedreads_consumer_plan_v2 export (via the
// src/core/m322_blood_filedreads_consumer.cpp bridge) against the stock FileReads mark movement
// (src/core/file_reads.cpp FileReads::next_landed :95-119) replicated inline: the per-sweep summary
// over a batch of in-flight blob reads (count of Ready among reading, the first Pending reading
// entry's states[] slot, and the outright Failed). Also drives a REAL CPU fixture: a temporary pack
// file whose blobs are read through real platform::pread (the producer side landing them Ready), with
// the mark movement consuming the resulting states.
//
// Covers the consumer-side mark movement on the pack loader side: an all-pending batch, some landed,
// an outright failure, a mixed batch with a non-reading entry, an empty batch and a no-reading batch.
//
// CPU-only: no GPU / vmm / model load. The DLL is loaded at runtime from the harness's own directory.
#include "basalt/core/m322_blood_filedreads_consumer.hpp"
#include "basalt/platform/file.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace basalt::core::m322;
namespace plat = basalt::platform;

namespace {

int g_bad = 0;
int g_calls = 0;
constexpr uint64_t kNone = 18446744073709551615ull;   // no first pending (all ones)

// The stock mark movement summary (FileReads::next_landed), replicated. first_pending_entry is the
// states[] slot of the first Pending reading entry, or kNone for none.
struct StockMark { int count=0; uint64_t first_pending_entry=kNone; int failed=0; uint64_t processed=0,ready_mask=0; };
StockMark stock_mark(int n, const uint64_t* state, const uint64_t*, const uint64_t* reading) {
    StockMark s;
    for (int i = 0; i < n; ++i) {
        s.processed=uint64_t(i+1);
        if (!reading[i]) continue;
        if (state[i]==0) { if(s.first_pending_entry==kNone)s.first_pending_entry=uint64_t(i); }
        else if(state[i]==1){ ++s.count;s.ready_mask|=uint64_t{1}<<i; }
        else { s.failed=1;break; }
    }
    return s;
}

void check(const char* name, int n, const std::vector<uint64_t>& state, const std::vector<uint64_t>& index,
           const std::vector<uint64_t>& reading) {
    const StockMark s = stock_mark(n, state.data(), index.data(), reading.data());
    ConsumerMarkPlan p;
    const bool ok = filereads_consumer_plan(uint64_t(n), state.data(), reading.data(), p);
    if (!ok) {
        std::printf("  [%s] FAIL bridge refused (status=%d)\n", name, (int)last_status());
        ++g_bad; return;
    }
    ++g_calls;
    const bool match = p.count == uint64_t(s.count) && p.first_pending_entry == s.first_pending_entry &&
                       p.failed == uint64_t(s.failed) && p.processed==s.processed && p.ready_mask==s.ready_mask && p.code == 0;
    if (!match) {
        std::printf("  [%s] FAIL mismatch count=%llu first=%llu failed=%llu (stock count=%d first=%llu "
                    "failed=%d)\n", name, (unsigned long long)p.count,
                    (unsigned long long)p.first_pending_entry, (unsigned long long)p.failed, s.count,
                    (unsigned long long)s.first_pending_entry, s.failed);
        ++g_bad; return;
    }
    std::printf("  [%s] ok count=%llu first=%llu failed=%llu\n", name, (unsigned long long)p.count,
                (unsigned long long)p.first_pending_entry, (unsigned long long)p.failed);
}

// A real temp-file fixture: read blobs through real platform::pread (the producer landing them Ready),
// one blob left Pending, and run the mark movement over the resulting states.
void real_fixture() {
    const std::string path = "m322_consumer_fixture.bin";
    int wfd = plat::open_write_utf8(path);
    if (wfd < 0) { std::printf("  [real_fixture] FAIL open_write_utf8\n"); ++g_bad; return; }
    // 3 blobs of 4096 bytes each at offsets 0 / 4096 / 8192.
    std::vector<uint8_t> data(3 * 4096, 0xCD);
    if (!plat::pwrite_all(wfd, data.data(), data.size(), 0)) {
        std::printf("  [real_fixture] FAIL pwrite_all\n"); ++g_bad; plat::close_fd(wfd); return;
    }
    plat::close_fd(wfd);
    int fd = plat::open_fd_utf8(path);
    if (fd < 0) { std::printf("  [real_fixture] FAIL open_fd_utf8\n"); ++g_bad; return; }

    const int n = 3;
    std::vector<uint64_t> state(n, 0);   // all Pending initially
    std::vector<uint64_t> index(n);
    std::vector<uint64_t> reading(n, 1);
    std::vector<uint8_t> buf(4096);
    for (int i = 0; i < n; ++i) index[i] = uint64_t(i);
    // The producer reads blob 0 and 1 (landing them Ready); blob 2 is left Pending (not yet read).
    for (int i = 0; i < 2; ++i) {
        const int64_t got = plat::pread(fd, buf.data(), 4096, uint64_t(i) * 4096);
        state[i] = (got == 4096) ? 1 : 2;   // Ready if the read landed, else Failed
    }
    plat::close_fd(fd);
    std::remove(path.c_str());

    const StockMark sm = stock_mark(n, state.data(), index.data(), reading.data());
    ConsumerMarkPlan p;
    const bool ok = filereads_consumer_plan(uint64_t(n), state.data(), reading.data(), p);
    if (!ok) { std::printf("  [real_fixture] FAIL bridge refused\n"); ++g_bad; return; }
    ++g_calls;
    if (p.count != uint64_t(sm.count) || p.first_pending_entry != sm.first_pending_entry ||
        p.failed != uint64_t(sm.failed)||p.processed!=sm.processed||p.ready_mask!=sm.ready_mask) {
        std::printf("  [real_fixture] FAIL mismatch count=%llu first=%llu failed=%llu (stock count=%d "
                    "first=%llu failed=%d)\n", (unsigned long long)p.count,
                    (unsigned long long)p.first_pending_entry, (unsigned long long)p.failed, sm.count,
                    (unsigned long long)sm.first_pending_entry, sm.failed);
        ++g_bad; return;
    }
    std::printf("  [real_fixture] ok blob0/1 landed Ready via real pread, blob2 Pending: count=%llu "
                "first=%llu failed=%llu\n", (unsigned long long)p.count,
                (unsigned long long)p.first_pending_entry, (unsigned long long)p.failed);
}

}  // namespace

int main() {
    putenv("BLOOD_M322_FILEREADS_CONSUMER=1");
    std::printf("M322 FileReads consumer-side mark-movement harness (CPU-only, blood bridge vs stock "
                "FileReads::next_landed + a real temp-file pread fixture)\n");

    check("all_pending", 3, {0, 0, 0}, {0, 1, 2}, {1, 1, 1});
    check("some_ready", 3, {1, 0, 1}, {0, 1, 2}, {1, 1, 1});
    check("one_failed", 3, {1, 2, 0}, {0, 1, 2}, {1, 1, 1});
    check("mixed_not_reading", 3, {0, 1, 2}, {0, 1, 2}, {1, 0, 1});
    check("empty", 0, {}, {}, {});
    check("no_reading", 2, {0, 1}, {0, 1}, {0, 0});
    check("all_ready", 4, {1, 1, 1, 1}, {0, 1, 2, 3}, {1, 1, 1, 1});
    check("failed_first_pending_later", 3, {0, 2, 1}, {5, 6, 7}, {1, 1, 1});

    real_fixture();

    // The runtime gate: OFF / ON / ZERO in one process.
    putenv("BLOOD_M322_FILEREADS_CONSUMER=0");
    ConsumerMarkPlan poff;
    std::vector<uint64_t> st{1}, ix{0}, rd{1};
    const bool off_ok = filereads_consumer_plan(1, st.data(), rd.data(), poff);
    putenv("BLOOD_M322_FILEREADS_CONSUMER=");
    ConsumerMarkPlan pzero;
    const bool zero_ok = filereads_consumer_plan(1, st.data(), rd.data(), pzero);
    putenv("BLOOD_M322_FILEREADS_CONSUMER=1");
    const int gate_off = off_ok ? 0 : 1;
    const int gate_zero = zero_ok ? 0 : 1;
    std::printf("  [runtime_gate] off=%d on=%d zero=%d (1 = bridge refused -> stock)\n", gate_off, 0, gate_zero);
    if (gate_off != 1 || gate_zero != 1) { std::printf("  [runtime_gate] FAIL\n"); ++g_bad; }

    std::printf("M322 blood calls (success-only consumed): %d\n", g_calls);
    if (g_bad) { std::printf("M322_FILEREADS_CONSUMER_HARNESS_FAIL %d bad\n", g_bad); return 1; }
    std::printf("M322_FILEREADS_CONSUMER_HARNESS_OK 9 cases, 0 bad\n");
    return 0;
}