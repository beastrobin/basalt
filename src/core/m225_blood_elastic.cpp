// src/core/m225_blood_elastic.cpp - the M225 ElasticArray policy Blood ABI bridge. Loads
// blood_m193.dll once, packs each policy decision's flat input the pure Blood m225_elastic_policy
// export expects and hands the decision back. The stock ElasticArray consumes it under
// BLOOD_M225_ELASTIC_POLICY=1; a missing DLL or a Blood error is fatal (fail closed).
#include "basalt/core/m225_blood_elastic.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>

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

std::atomic<uint64_t> g_m225_calls{0};
#ifdef _WIN32
typedef uint64_t (*M225Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
M225Fn g_m225 = nullptr;
bool g_m225_tried = false;
bool m225_load(std::string& err) {
    if (g_m225 != nullptr) return true;
    if (g_m225_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_m225_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_M225_ELASTIC_POLICY=1 but blood_m193.dll did not load"; return false; }
    g_m225 = (M225Fn) GetProcAddress(h, "m225_elastic_policy");
    if (g_m225 == nullptr) { err = "blood_m193.dll is missing m225_elastic_policy"; return false; }
    return true;
}
bool m225_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    if (!m225_load(err)) return false;
    std::vector<uint8_t> errbuf(512, 0);
    g_m225_calls.fetch_add(1, std::memory_order_relaxed);
    const uint64_t rc = g_m225(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    if (rc != 0) {
        err = std::string((char*) errbuf.data());
        if (err.empty()) err = "Blood elastic policy failed";
        return false;
    }
    return true;
}
#endif
}  // namespace

namespace basalt::core::m225 {

bool blood_elastic_enabled() {
    const char* e = std::getenv("BLOOD_M225_ELASTIC_POLICY");
    return e != nullptr && std::string(e) == "1";
}
uint64_t call_count() { return g_m225_calls.load(std::memory_order_relaxed); }

OpenReservation blood_open_reservation(uint64_t bytes, uint64_t granule, uint64_t step_granules) {
    OpenReservation r;
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(24, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, bytes);
    wr_u64(in.data(), 16, granule);
    wr_u64(in.data(), 24, step_granules);
    if (!m225_run(in, out, err)) return r;   // fail closed: no reservation
    r.res = rd_u64(out.data(), 0);
    r.step = rd_u64(out.data(), 8);
    r.ok = rd_u64(out.data(), 16) != 0;
#endif
    return r;
}

uint64_t blood_span(uint64_t bytes, uint64_t reserved, uint64_t gran, uint64_t step, bool has_base, bool plain) {
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, bytes);
    wr_u64(in.data(), 16, reserved);
    wr_u64(in.data(), 24, gran);
    wr_u64(in.data(), 32, step);
    wr_u64(in.data(), 40, (has_base ? 1ULL : 0ULL) | (plain ? 2ULL : 0ULL));
    if (!m225_run(in, out, err)) return 0;   // fail closed
    return rd_u64(out.data(), 0);
#else
    (void) bytes; (void) reserved; (void) gran; (void) step; (void) has_base; (void) plain;
    return 0;
#endif
}

uint64_t blood_growth(uint64_t bytes, uint64_t backed, uint64_t reserved, uint64_t gran, uint64_t step,
                      bool has_base, bool plain) {
#ifdef _WIN32
    std::vector<uint8_t> in(56, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, bytes);
    wr_u64(in.data(), 16, backed);
    wr_u64(in.data(), 24, reserved);
    wr_u64(in.data(), 32, gran);
    wr_u64(in.data(), 40, step);
    wr_u64(in.data(), 48, (has_base ? 1ULL : 0ULL) | (plain ? 2ULL : 0ULL));
    if (!m225_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) bytes; (void) backed; (void) reserved; (void) gran; (void) step; (void) has_base; (void) plain;
    return 0;
#endif
}

uint64_t blood_reclaimable(uint64_t n, uint64_t bytes, bool unusable, bool plain, bool has_base,
                           const std::vector<Extent>& extents) {
#ifdef _WIN32
    std::vector<uint8_t> in(32 + n * 24, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, n);
    wr_u64(in.data(), 16, bytes);
    wr_u64(in.data(), 24, (unusable ? 1ULL : 0ULL) | (plain ? 2ULL : 0ULL) | (has_base ? 4ULL : 0ULL));
    for (uint64_t i = 0; i < n; ++i) {
        wr_u64(in.data(), 32 + i * 24, extents[i].off);
        wr_u64(in.data(), 32 + i * 24 + 8, extents[i].bytes);
        wr_u64(in.data(), 32 + i * 24 + 16, extents[i].exclusive);
    }
    if (!m225_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) n; (void) bytes; (void) unusable; (void) plain; (void) has_base; (void) extents;
    return 0;
#endif
}

TrimPolicy blood_trim_policy(uint64_t n, uint64_t bytes, uint64_t backed, bool unusable, bool plain,
                             bool has_base, const std::vector<Extent>& extents) {
    TrimPolicy r;
#ifdef _WIN32
    std::vector<uint8_t> in(40 + n * 16, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, n);
    wr_u64(in.data(), 16, bytes);
    wr_u64(in.data(), 24, backed);
    wr_u64(in.data(), 32, (unusable ? 1ULL : 0ULL) | (plain ? 2ULL : 0ULL) | (has_base ? 4ULL : 0ULL));
    for (uint64_t i = 0; i < n; ++i) {
        wr_u64(in.data(), 40 + i * 16, extents[i].off);
        wr_u64(in.data(), 40 + i * 16 + 8, extents[i].bytes);
    }
    if (!m225_run(in, out, err)) return r;
    r.n_trim = rd_u64(out.data(), 0);
    r.new_backed = rd_u64(out.data(), 8);
#endif
    return r;
}

EnsureChunk blood_ensure_chunk(uint64_t n, uint64_t gran, uint64_t step, bool has_reservoir, bool shareable,
                               bool host_vmm, uint64_t free_pages) {
    EnsureChunk r;
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(32, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, n);
    wr_u64(in.data(), 16, gran);
    wr_u64(in.data(), 24, step);
    wr_u64(in.data(), 32, (has_reservoir ? 1ULL : 0ULL) | (shareable ? 2ULL : 0ULL) | (host_vmm ? 4ULL : 0ULL));
    wr_u64(in.data(), 40, free_pages);
    if (!m225_run(in, out, err)) return r;
    r.max_chunk = rd_u64(out.data(), 0);
    r.chunk_cap = rd_u64(out.data(), 8);
    r.pages = rd_u64(out.data(), 16);
    r.fresh = rd_u64(out.data(), 24);
#endif
    return r;
}

}  // namespace basalt::core::m225