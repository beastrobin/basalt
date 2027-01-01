// src/core/m241_blood_peer_block.cpp - the M241 peer block sizing Blood ABI bridge. Loads
// blood_m193.dll once, packs each decision's flat input the pure Blood m241_peer_block export expects
// and hands the decision back. The stock core::policy peer block sizing consumes it under
// BLOOD_M241_PEER_BLOCK=1; a missing DLL or a Blood error is fatal (fail closed).
#include "basalt/core/m241_blood_peer_block.hpp"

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
int64_t rd_i64(const uint8_t* b, size_t off) { int64_t v = 0; memcpy(&v, b + off, 8); return v; }

std::atomic<uint64_t> g_m241_calls{0};
#ifdef _WIN32
typedef uint64_t (*M241Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
M241Fn g_m241 = nullptr;
bool g_m241_tried = false;
bool m241_load(std::string& err) {
    if (g_m241 != nullptr) return true;
    if (g_m241_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_m241_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_M241_PEER_BLOCK=1 but blood_m193.dll did not load"; return false; }
    g_m241 = (M241Fn) GetProcAddress(h, "m241_peer_block");
    if (g_m241 == nullptr) { err = "blood_m193.dll is missing m241_peer_block"; return false; }
    return true;
}
bool m241_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    if (!m241_load(err)) return false;
    std::vector<uint8_t> errbuf(512, 0);
    g_m241_calls.fetch_add(1, std::memory_order_relaxed);
    const uint64_t rc = g_m241(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    if (rc != 0) {
        err = std::string((char*) errbuf.data());
        if (err.empty()) err = "Blood peer block policy failed";
        return false;
    }
    return true;
}
#endif
}  // namespace

namespace basalt::core::m241 {

bool blood_peer_block_enabled() {
    const char* e = std::getenv("BLOOD_M241_PEER_BLOCK");
    return e != nullptr && std::string(e) == "1";
}
uint64_t call_count() { return g_m241_calls.load(std::memory_order_relaxed); }

PeerBlocks blood_split_by_bytes(const std::vector<uint64_t>& layer_bytes, const std::vector<uint64_t>& room,
                                const std::vector<uint64_t>& reserves, int n_expert, int& homes) {
    PeerBlocks r;
#ifdef _WIN32
    const uint64_t L = layer_bytes.size(), n = room.size();
    std::vector<uint8_t> in(32 + L * 8 + n * 8 + n * 8, 0), out(16 + n * 16 + (n + 1) * (L + 1) * 8 + n * 16 + 64, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, L);
    wr_u64(in.data(), 16, n);
    wr_u64(in.data(), 24, (uint64_t) n_expert);
    for (uint64_t i = 0; i < L; ++i) wr_u64(in.data(), 32 + i * 8, layer_bytes[i]);
    for (uint64_t i = 0; i < n; ++i) wr_u64(in.data(), 32 + L * 8 + i * 8, i < room.size() ? room[i] : 0);
    for (uint64_t i = 0; i < n; ++i) wr_u64(in.data(), 32 + L * 8 + n * 8 + i * 8, i < reserves.size() ? reserves[i] : 0);
    if (!m241_run(in, out, err)) return r;
    homes = (int) rd_i64(out.data(), 0);
    r.lo.assign((size_t) n, 0);
    r.hi.assign((size_t) n, 0);
    for (uint64_t i = 0; i < n; ++i) r.lo[i] = (int) rd_i64(out.data(), 16 + i * 8);
    for (uint64_t i = 0; i < n; ++i) r.hi[i] = (int) rd_i64(out.data(), 16 + n * 8 + i * 8);
#endif
    return r;
}

int blood_compact_peer_slots(const std::vector<int>& lo, const std::vector<int>& hi,
                             const std::vector<uint64_t>& ranked_bytes, int n_layers, int n_expert,
                             const std::vector<int>& rank_offset, const std::vector<uint64_t>& room,
                             const std::vector<uint64_t>& reserve, uint64_t read_past) {
#ifdef _WIN32
    const uint64_t n = lo.size(), L = (uint64_t) n_layers;
    // [32] lo[n], [32+n*8] hi[n], [32+n*16] L, [40+n*16] ranked[L*n_expert], [..+L*n_expert*8] rank_offset[L],
    // then room[n], reserve[n].
    const uint64_t ranked_base = 40 + n * 16;
    const uint64_t rank_off_base = ranked_base + L * n_expert * 8;
    const uint64_t room_base = rank_off_base + L * 8;
    const uint64_t res_base = room_base + n * 8;
    std::vector<uint8_t> in(room_base + n * 8 + n * 8 + 64, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, n);
    wr_u64(in.data(), 16, (uint64_t) n_expert);
    wr_u64(in.data(), 24, read_past);
    for (uint64_t i = 0; i < n; ++i) wr_u64(in.data(), 32 + i * 8, (uint64_t) lo[i]);
    for (uint64_t i = 0; i < n; ++i) wr_u64(in.data(), 32 + n * 8 + i * 8, (uint64_t) hi[i]);
    wr_u64(in.data(), 32 + n * 16, L);
    for (uint64_t i = 0; i < L * (uint64_t) n_expert; ++i) wr_u64(in.data(), ranked_base + i * 8, ranked_bytes[i]);
    for (uint64_t i = 0; i < L; ++i) wr_u64(in.data(), rank_off_base + i * 8, (uint64_t) rank_offset[i]);
    for (uint64_t i = 0; i < n; ++i) wr_u64(in.data(), room_base + i * 8, i < room.size() ? room[i] : 0);
    for (uint64_t i = 0; i < n; ++i) wr_u64(in.data(), res_base + i * 8, i < reserve.size() ? reserve[i] : 0);
    if (!m241_run(in, out, err)) return 0;
    return (int) rd_i64(out.data(), 0);
#else
    (void) lo; (void) hi; (void) ranked_bytes; (void) n_layers; (void) n_expert; (void) rank_offset;
    (void) room; (void) reserve; (void) read_past;
    return 0;
#endif
}

int blood_uniform_peer_slots(const std::vector<uint64_t>& room, const std::vector<uint64_t>& block_bytes,
                             uint64_t reserve, int n_expert) {
#ifdef _WIN32
    const uint64_t n = room.size();
    std::vector<uint8_t> in(32 + n * 8 + n * 8, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, n);
    wr_u64(in.data(), 16, (uint64_t) n_expert);
    wr_u64(in.data(), 24, reserve);
    for (uint64_t i = 0; i < n; ++i) wr_u64(in.data(), 32 + i * 8, room[i]);
    for (uint64_t i = 0; i < n; ++i) wr_u64(in.data(), 32 + n * 8 + i * 8, i < block_bytes.size() ? block_bytes[i] : 0);
    if (!m241_run(in, out, err)) return 0;
    return (int) rd_i64(out.data(), 0);
#else
    (void) room; (void) block_bytes; (void) reserve; (void) n_expert;
    return 0;
#endif
}

}  // namespace basalt::core::m241