// src/core/m243_blood_peer_promo.cpp - the M243 peer promotion Blood ABI bridge. Loads blood_m193.dll
// once, packs each decision's flat input the pure Blood m243_peer_promo export expects and hands the
// decision back. The stock core::policy peer promotion consumes it under BLOOD_M243_PEER_PROMO=1; a
// missing DLL or a Blood error is fatal (fail closed). Floats are packed as their IEEE bits (f64 in a
// u64, f32 in the low 32).
#include "basalt/core/m243_blood_peer_promo.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>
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
uint64_t f64_bits(double d) { uint64_t b = 0; memcpy(&b, &d, 8); return b; }
uint64_t f32_bits(float f) { uint32_t b = 0; memcpy(&b, &f, 4); return b; }

std::atomic<uint64_t> g_m243_calls{0};
#ifdef _WIN32
typedef uint64_t (*M243Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
M243Fn g_m243 = nullptr;
bool g_m243_tried = false;
bool m243_load(std::string& err) {
    if (g_m243 != nullptr) return true;
    if (g_m243_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_m243_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_M243_PEER_PROMO=1 but blood_m193.dll did not load"; return false; }
    g_m243 = (M243Fn) GetProcAddress(h, "m243_peer_promo");
    if (g_m243 == nullptr) { err = "blood_m193.dll is missing m243_peer_promo"; return false; }
    return true;
}
bool m243_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    if (!m243_load(err)) return false;
    std::vector<uint8_t> errbuf(512, 0);
    g_m243_calls.fetch_add(1, std::memory_order_relaxed);
    const uint64_t rc = g_m243(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    if (rc != 0) {
        err = std::string((char*) errbuf.data());
        if (err.empty()) err = "Blood peer promotion policy failed";
        return false;
    }
    return true;
}
#endif
}  // namespace

namespace basalt::core::m243 {

bool blood_peer_promo_enabled() {
    const char* e = std::getenv("BLOOD_M243_PEER_PROMO");
    return e != nullptr && std::string(e) == "1";
}
uint64_t call_count() { return g_m243_calls.load(std::memory_order_relaxed); }

bool blood_prefer_peer_promotion(uint64_t peer_stamp, uint64_t main_stamp, bool has_main, double main_gbps,
                                 double peer_gbps, float ema_main, float ema_peer, bool uniform_blobs) {
#ifdef _WIN32
    std::vector<uint8_t> in(72, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, peer_stamp);
    wr_u64(in.data(), 16, main_stamp);
    wr_u64(in.data(), 24, has_main ? 1 : 0);
    wr_u64(in.data(), 32, f64_bits(main_gbps));
    wr_u64(in.data(), 40, f64_bits(peer_gbps));
    wr_u64(in.data(), 48, f32_bits(ema_main));
    wr_u64(in.data(), 56, f32_bits(ema_peer));
    wr_u64(in.data(), 64, uniform_blobs ? 1 : 0);
    if (!m243_run(in, out, err)) return false;
    return rd_u64(out.data(), 0) != 0;
#else
    (void) peer_stamp; (void) main_stamp; (void) has_main; (void) main_gbps; (void) peer_gbps;
    (void) ema_main; (void) ema_peer; (void) uniform_blobs;
    return false;
#endif
}

int blood_peer_rebalance_dir(double main_gbps, double peer_gbps, float ema_main, float ema_peer) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, f64_bits(main_gbps));
    wr_u64(in.data(), 16, f64_bits(peer_gbps));
    wr_u64(in.data(), 24, f32_bits(ema_main));
    wr_u64(in.data(), 32, f32_bits(ema_peer));
    if (!m243_run(in, out, err)) return 0;
    return (int) rd_u64(out.data(), 0);
#else
    (void) main_gbps; (void) peer_gbps; (void) ema_main; (void) ema_peer;
    return 0;
#endif
}

}  // namespace basalt::core::m243