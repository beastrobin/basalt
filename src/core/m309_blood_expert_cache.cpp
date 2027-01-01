// src/core/m309_blood_expert_cache.cpp - the M309 expert-cache elastic shrink / grow host-decision Blood
// ABI bridge. Loads blood_m193.dll once, packs the ExpertCache segment layout (off[]/size[]), mapped_segs_,
// keep_bytes/want_bytes, slots_, blob_, full_bytes and the open_sized slot-end table off_ into the flat
// in buffer the pure Blood m309_expert_cache_shrink_grow export expects (mode 0 shrink / mode 1 grow), and
// hands back the host decision (keep / grow count, kept_bytes / new_mapped_segs, slots_after / live_slots,
// early_true). The stock src/core/expert_cache.cpp shrink / grow consumes it under BLOOD_M309_EXPERT_CACHE=1;
// C keeps the device halves (cudaDeviceSynchronize, vmm::map / vmm::unmap, cuda_checkpoint, the residency_
// table mutation). A missing DLL or a Blood error leaves ok = false so the consumer keeps the stock path
// (precise fallback). Success-only.
#include "basalt/core/m309_blood_expert_cache.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace {
void wr_u64(uint8_t* b, size_t off, uint64_t v) { memcpy(b + off, &v, 8); }
uint64_t rd_u64(const uint8_t* b, size_t off) { uint64_t v = 0; memcpy(&v, b + off, 8); return v; }
uint64_t sx(int64_t v) { return (uint64_t) v; }

std::atomic<uint64_t> g_m309_calls{0};
#ifdef _WIN32
typedef uint64_t (*M309Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
M309Fn g_m309 = nullptr;
// M309 fix (Sol audit): the load-once was an unsynchronized g_m309/g_m309_tried pair - two threads could
// both see g_m309 == nullptr, both LoadLibrary, and race the pointer write. std::call_once makes the
// first-load atomic and typed: every caller waits for the one loader, then reads a fully-written g_m309.
std::once_flag g_m309_once;
bool g_m309_load_ok = false;

// Native-trap-safe raw call. A SEH exception (access violation, etc.) inside the Blood DLL would otherwise
// tear down the process; catch it and return a sentinel so m309_run can fail closed to the stock path.
uint64_t m309_call_raw(M309Fn fn, const uint8_t* in, size_t in_len, uint8_t* out, size_t out_len,
                       uint8_t* err, size_t err_len) {
    __try {
        return fn(in, in_len, out, out_len, err, err_len);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return 0xFFFFFFFFFFFFFFFFull;  // native trap sentinel.
    }
}

bool m309_load(std::string& err) {
    std::call_once(g_m309_once, [] {
        HMODULE h = LoadLibraryA("blood_m193.dll");
        if (h != nullptr) {
            g_m309 = (M309Fn) GetProcAddress(h, "m309_expert_cache_shrink_grow");
            g_m309_load_ok = (g_m309 != nullptr);
        }
    });
    if (!g_m309_load_ok) { err = "blood_m193.dll missing m309_expert_cache_shrink_grow"; return false; }
    return true;
}
bool m309_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out) {
    std::string err;
    if (!m309_load(err)) return false;
    std::vector<uint8_t> errbuf(512, 0);
    const uint64_t rc = m309_call_raw(g_m309, in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    if (rc == 0xFFFFFFFFFFFFFFFFull) return false;  // native trap inside the Blood DLL: fail closed.
    if (rc != 0) return false;
    g_m309_calls.fetch_add(1, std::memory_order_relaxed);
    return true;
}
#endif
}  // namespace

namespace basalt::core::m309 {

std::uint64_t m309_calls() { return g_m309_calls.load(std::memory_order_relaxed); }

// M309 fix (Sol audit): explicit runtime opt-in. The compile-time BLOOD_M309_EXPERT_CACHE macro only gates
// whether the Blood path is compiled in (and `#ifdef` was true even for a defined =0); the consumer
// additionally requires this runtime env gate so OFF/ON can be compared in one process and a
// defined-but-zero macro does not silently enable the Blood path.
bool blood_enabled() {
    // Read the env var on every call (not a one-shot static) so a single process can compare OFF/ON by
    // toggling BLOOD_M309_EXPERT_CACHE between consumer calls.
    const char* e = std::getenv("BLOOD_M309_EXPERT_CACHE");
    return e != nullptr && e[0] == '1';
}

bool expert_cache_shrink_grow(int mode, const std::vector<int64_t>& off, const std::vector<int64_t>& size,
                              int64_t mapped_segs, int64_t kwant, int64_t n_segs, int64_t slots,
                              int64_t blob, int64_t full_bytes, const std::vector<uint64_t>& slot_ends,
                              Result& r) {
#ifdef _WIN32
    const size_t n = (size_t) n_segs;
    const size_t noff = slot_ends.size();
    // IN layout: header scalars at 384-432, arrays at 512+ (off[] n_segs, size[] n_segs, slot_ends noff).
    const size_t HDR = 512;
    const size_t off_at = HDR;
    const size_t size_at = off_at + n * 8;
    const size_t slotend_at = size_at + n * 8;
    const size_t total = slotend_at + noff * 8;
    std::vector<uint8_t> in(total, 0);
    std::vector<uint8_t> out(total, 0);
    wr_u64(in.data(), 0, sx((int64_t) mode));
    wr_u64(in.data(), 384, sx(mapped_segs));
    wr_u64(in.data(), 392, sx(kwant));
    wr_u64(in.data(), 400, sx(n_segs));
    wr_u64(in.data(), 408, sx(slots));
    wr_u64(in.data(), 416, sx(blob));
    wr_u64(in.data(), 424, sx(full_bytes));
    wr_u64(in.data(), 432, sx((int64_t) noff));
    for (size_t i = 0; i < n; ++i) wr_u64(in.data(), off_at + i * 8, sx(off[i]));
    for (size_t i = 0; i < n; ++i) wr_u64(in.data(), size_at + i * 8, sx(size[i]));
    for (size_t i = 0; i < noff; ++i) wr_u64(in.data(), slotend_at + i * 8, sx(slot_ends[i]));
    if (!m309_run(in, out)) return false;
    r.ok = true;
    r.count = (int64_t) rd_u64(out.data(), 8);
    r.kept_or_newmapped = (int64_t) rd_u64(out.data(), 16);
    r.slots_after = (int64_t) rd_u64(out.data(), 24);
    r.early_true = rd_u64(out.data(), 32) != 0;
    return true;
#else
    (void) mode; (void) off; (void) size; (void) mapped_segs; (void) kwant; (void) n_segs;
    (void) slots; (void) blob; (void) full_bytes; (void) slot_ends;
    return false;
#endif
}

}  // namespace basalt::core::m309