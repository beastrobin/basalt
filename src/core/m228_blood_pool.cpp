// src/core/m228_blood_pool.cpp - the M228 checkpoint pool policy Blood ABI bridge. Loads
// blood_m193.dll once, packs each policy decision's flat input the pure Blood m228_pool_policy export
// expects and hands the decision back. The stock CheckpointPool consumes it under
// BLOOD_M228_POOL_POLICY=1; a missing DLL or a Blood error is fatal (fail closed).
#include "basalt/core/m228_blood_pool.hpp"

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

std::atomic<uint64_t> g_m228_calls{0};
#ifdef _WIN32
typedef uint64_t (*M228Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
M228Fn g_m228 = nullptr;
bool g_m228_tried = false;
bool m228_load(std::string& err) {
    if (g_m228 != nullptr) return true;
    if (g_m228_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_m228_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_M228_POOL_POLICY=1 but blood_m193.dll did not load"; return false; }
    g_m228 = (M228Fn) GetProcAddress(h, "m228_pool_policy");
    if (g_m228 == nullptr) { err = "blood_m193.dll is missing m228_pool_policy"; return false; }
    return true;
}
bool m228_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    if (!m228_load(err)) return false;
    std::vector<uint8_t> errbuf(512, 0);
    g_m228_calls.fetch_add(1, std::memory_order_relaxed);
    const uint64_t rc = g_m228(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    if (rc != 0) {
        err = std::string((char*) errbuf.data());
        if (err.empty()) err = "Blood pool policy failed";
        return false;
    }
    return true;
}
#endif
}  // namespace

namespace basalt::core::m228 {

bool blood_pool_enabled() {
    const char* e = std::getenv("BLOOD_M228_POOL_POLICY");
    return e != nullptr && std::string(e) == "1";
}
uint64_t call_count() { return g_m228_calls.load(std::memory_order_relaxed); }

TakeOwnership blood_take_ownership(uint64_t bytes, uint64_t kMinBytes, uint64_t kAlign,
                                   const std::vector<BlockFull>& blocks) {
    TakeOwnership r;
#ifdef _WIN32
    const uint64_t n = blocks.size();
    std::vector<uint8_t> in(40 + n * 32, 0), out(40, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, bytes);
    wr_u64(in.data(), 16, kMinBytes);
    wr_u64(in.data(), 24, kAlign);
    wr_u64(in.data(), 32, n);
    for (uint64_t i = 0; i < n; ++i) {
        wr_u64(in.data(), 40 + i * 32, blocks[i].ptr);
        wr_u64(in.data(), 40 + i * 32 + 8, blocks[i].bytes);
        wr_u64(in.data(), 40 + i * 32 + 16, blocks[i].locked ? 1 : 0);
        wr_u64(in.data(), 40 + i * 32 + 24, blocks[i].reserved ? 1 : 0);
    }
    if (!m228_run(in, out, err)) return r;   // fail closed: a fresh allocation
    r.action = rd_u64(out.data(), 0);
    r.block_index = rd_u64(out.data(), 8);
    r.take_bytes = rd_u64(out.data(), 16);
    r.split = rd_u64(out.data(), 24) != 0;
    r.result_ptr = rd_u64(out.data(), 32);
#endif
    return r;
}

GiveCoalesce blood_give_coalesce(uint64_t ptr, uint64_t bytes, bool is_piece, uint64_t kMaxBlocks,
                                 uint64_t kMinBytes, uint64_t kAlign, bool in_reserved, uint64_t r_start,
                                 uint64_t r_bytes, const std::vector<BlockFull>& blocks) {
    GiveCoalesce r;
#ifdef _WIN32
    const uint64_t n = blocks.size();
    std::vector<uint8_t> in(88 + n * 24, 0), out(32, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, ptr);
    wr_u64(in.data(), 16, bytes);
    wr_u64(in.data(), 24, is_piece ? 1 : 0);
    wr_u64(in.data(), 32, kMaxBlocks);
    wr_u64(in.data(), 40, kMinBytes);
    wr_u64(in.data(), 48, kAlign);
    wr_u64(in.data(), 56, in_reserved ? 1 : 0);
    wr_u64(in.data(), 64, r_start);
    wr_u64(in.data(), 72, r_bytes);
    wr_u64(in.data(), 80, n);
    for (uint64_t i = 0; i < n; ++i) {
        wr_u64(in.data(), 88 + i * 24, blocks[i].ptr);
        wr_u64(in.data(), 88 + i * 24 + 8, blocks[i].bytes);
        wr_u64(in.data(), 88 + i * 24 + 16, blocks[i].reserved ? 1 : 0);
    }
    if (!m228_run(in, out, err)) return r;   // fail closed: drop
    r.lo = rd_u64(out.data(), 0);
    r.hi = rd_u64(out.data(), 8);
    r.action = rd_u64(out.data(), 16);
    r.reserved_piece = rd_u64(out.data(), 24) != 0;
#endif
    return r;
}

ReleasePooled blood_release_pooled(const std::vector<BlockLean>& blocks) {
    ReleasePooled r;
#ifdef _WIN32
    const uint64_t n = blocks.size();
    std::vector<uint8_t> in(16 + n * 16, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, n);
    for (uint64_t i = 0; i < n; ++i) {
        wr_u64(in.data(), 16 + i * 16, blocks[i].bytes);
        wr_u64(in.data(), 16 + i * 16 + 8, blocks[i].reserved ? 1 : 0);
    }
    if (!m228_run(in, out, err)) return r;
    r.reclaim_bytes = rd_u64(out.data(), 0);
    r.n_reclaimed = rd_u64(out.data(), 8);
#endif
    return r;
}

uint64_t blood_states_in_piece(uint64_t piece_bytes, uint64_t bytes, uint64_t kMinBytes, uint64_t kAlign) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, piece_bytes);
    wr_u64(in.data(), 16, bytes);
    wr_u64(in.data(), 24, kMinBytes);
    wr_u64(in.data(), 32, kAlign);
    if (!m228_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) piece_bytes; (void) bytes; (void) kMinBytes; (void) kAlign;
    return 0;
#endif
}

uint64_t blood_reserved_states(uint64_t bytes, uint64_t kMinBytes, uint64_t kAlign,
                               const std::vector<BlockLean>& blocks) {
#ifdef _WIN32
    const uint64_t n = blocks.size();
    std::vector<uint8_t> in(40 + n * 16, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, bytes);
    wr_u64(in.data(), 16, kMinBytes);
    wr_u64(in.data(), 24, kAlign);
    wr_u64(in.data(), 32, n);
    for (uint64_t i = 0; i < n; ++i) {
        wr_u64(in.data(), 40 + i * 16, blocks[i].bytes);
        wr_u64(in.data(), 40 + i * 16 + 8, blocks[i].reserved ? 1 : 0);
    }
    if (!m228_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) bytes; (void) kMinBytes; (void) kAlign; (void) blocks;
    return 0;
#endif
}

}  // namespace basalt::core::m228