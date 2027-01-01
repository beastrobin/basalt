// src/core/m316_blood_merge_table.cpp - the M316 tokenizer merge-table Blood ABI bridge. Loads
// blood_m193.dll once (std::call_once, thread-safe, typed), packs the merge-line count and the per-rank
// resolved token ids into the flat in buffer the pure Blood m316_merge_table_plan export expects, allocates the
// out buffer (header + the occupancy table + the per-rank plan), and hands back the table size, mask and each
// line's planned slot / key / rank / result. The stock src/program/tokenizer/bpe.cpp Tokenizer::load consumes
// it under BLOOD_M316_MERGE_TABLE=1; C keeps the merges.txt line parsing, the unspell through the byte
// alphabet, the by_bytes StringIdMap id lookups and the merges_[slot] = {key, rank, result} writes. A missing
// DLL, a Blood error or a native trap inside the DLL fails closed to the stock table construction.
// Success-only.
#include "basalt/core/m316_blood_merge_table.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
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

std::atomic<uint64_t> g_m316_calls{0};
#ifdef _WIN32
typedef uint64_t (*M316Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
M316Fn g_m316 = nullptr;
std::once_flag g_m316_once;

void m316_load_once() {
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) return;
    g_m316 = (M316Fn) GetProcAddress(h, "m316_merge_table_plan");
}

uint64_t m316_call_raw(M316Fn fn, const uint8_t* in, size_t in_n, uint8_t* out, size_t out_n,
                       uint8_t* err, size_t err_n) {
    __try {
        return fn(in, in_n, out, out_n, err, err_n);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return 0xFFFFFFFFFFFFFFFFull;
    }
}

bool m316_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out) {
    std::call_once(g_m316_once, m316_load_once);
    if (g_m316 == nullptr) return false;
    std::vector<uint8_t> errbuf(512, 0);
    const uint64_t rc = m316_call_raw(g_m316, in.data(), in.size(), out.data(), out.size(),
                                      errbuf.data(), errbuf.size());
    if (rc != 0) return false;
    g_m316_calls.fetch_add(1, std::memory_order_relaxed);
    return true;
}
#endif
}  // namespace

namespace basalt::core::m316 {

std::uint64_t m316_calls() { return g_m316_calls.load(std::memory_order_relaxed); }

bool blood_enabled() {
    const char* e = std::getenv("BLOOD_M316_MERGE_TABLE");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
}

bool merge_table_plan(uint64_t n_merges, const std::vector<RankIn>& ranks, Result& r) {
#ifdef _WIN32
    const size_t n_ranks = ranks.size();
    // The table size the Blood planner will compute (same formula), used only to size the out buffer.
    uint64_t cap = 1024;
    while (cap < n_merges * 2) cap <<= 1;
    const size_t occ_bytes = (size_t) cap * 8;
    const size_t plan_bytes = n_ranks * 32;
    // in[]: header (16 bytes) + per-rank (n_ranks * 24).
    std::vector<uint8_t> inbuf(16 + plan_bytes, 0);
    wr_u64(inbuf.data(), 0, n_merges);
    wr_u64(inbuf.data(), 8, n_ranks);
    for (size_t i = 0; i < n_ranks; ++i) {
        const size_t b = 16 + i * 24;
        wr_u64(inbuf.data(), b, (uint64_t) ranks[i].li);
        wr_u64(inbuf.data(), b + 8, (uint64_t) ranks[i].ri);
        wr_u64(inbuf.data(), b + 16, (uint64_t) ranks[i].mi);
    }
    // out[]: header (32) + occupancy (cap*8) + per-rank plan (n_ranks*32).
    std::vector<uint8_t> outbuf(32 + occ_bytes + plan_bytes, 0);
    if (!m316_run(inbuf, outbuf)) return false;
    r.ok = true;
    r.code = rd_u64(outbuf.data(), 0);
    r.cap = rd_u64(outbuf.data(), 8);
    r.mask = rd_u64(outbuf.data(), 16);
    r.ranks.clear();
    r.ranks.resize(n_ranks);
    const size_t plan_base = 32 + occ_bytes;
    for (size_t i = 0; i < n_ranks; ++i) {
        const size_t b = plan_base + i * 32;
        r.ranks[i].slot = rd_u64(outbuf.data(), b);
        r.ranks[i].key = rd_u64(outbuf.data(), b + 8);
        r.ranks[i].rank = rd_u64(outbuf.data(), b + 16);
        r.ranks[i].result = rd_u64(outbuf.data(), b + 24);
    }
    return true;
#else
    (void) n_merges;
    (void) ranks;
    (void) r;
    return false;
#endif
}

}  // namespace basalt::core::m316