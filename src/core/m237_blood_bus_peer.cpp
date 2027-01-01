// src/core/m237_blood_bus_peer.cpp - the M237 bus split / peer placement Blood ABI bridge. Loads
// blood_m193.dll once, packs each decision's flat input the pure Blood m237_bus_peer export expects
// and hands the decision back. The stock core::policy bus split / peer placement consume it under
// BLOOD_M237_BUS_PEER=1; a missing DLL or a Blood error is fatal (fail closed). Floats are packed as
// their IEEE bits (f32 in the low 32 of a u64, f64 in a u64).
#include "basalt/core/m237_blood_bus_peer.hpp"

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
uint64_t f32_bits(float f) { uint32_t b = 0; memcpy(&b, &f, 4); return b; }
float un_f32(uint64_t v) { uint32_t b = (uint32_t) v; float f = 0; memcpy(&f, &b, 4); return f; }
uint64_t f64_bits(double d) { uint64_t b = 0; memcpy(&b, &d, 8); return b; }
double un_f64(uint64_t v) { double d = 0; memcpy(&d, &v, 8); return d; }

std::atomic<uint64_t> g_m237_calls{0};
#ifdef _WIN32
typedef uint64_t (*M237Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
M237Fn g_m237 = nullptr;
bool g_m237_tried = false;
bool m237_load(std::string& err) {
    if (g_m237 != nullptr) return true;
    if (g_m237_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_m237_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_M237_BUS_PEER=1 but blood_m193.dll did not load"; return false; }
    g_m237 = (M237Fn) GetProcAddress(h, "m237_bus_peer");
    if (g_m237 == nullptr) { err = "blood_m193.dll is missing m237_bus_peer"; return false; }
    return true;
}
bool m237_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    if (!m237_load(err)) return false;
    std::vector<uint8_t> errbuf(512, 0);
    g_m237_calls.fetch_add(1, std::memory_order_relaxed);
    const uint64_t rc = g_m237(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    if (rc != 0) {
        err = std::string((char*) errbuf.data());
        if (err.empty()) err = "Blood bus / peer policy failed";
        return false;
    }
    return true;
}
#endif
}  // namespace

namespace basalt::core::m237 {

bool blood_bus_peer_enabled() {
    const char* e = std::getenv("BLOOD_M237_BUS_PEER");
    return e != nullptr && std::string(e) == "1";
}
uint64_t call_count() { return g_m237_calls.load(std::memory_order_relaxed); }

int blood_bus_count(int pinned, int file) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, (uint64_t) pinned);
    wr_u64(in.data(), 16, (uint64_t) file);
    if (!m237_run(in, out, err)) return 0;
    return (int) rd_i64(out.data(), 0);
#else
    (void) pinned; (void) file;
    return 0;
#endif
}

int blood_adaptive_bus_count(int pinned, int file, float share) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, (uint64_t) pinned);
    wr_u64(in.data(), 16, (uint64_t) file);
    wr_u64(in.data(), 24, f32_bits(share));
    if (!m237_run(in, out, err)) return 0;
    return (int) rd_i64(out.data(), 0);
#else
    (void) pinned; (void) file; (void) share;
    return 0;
#endif
}

BusSplit blood_cold_bus_split(int copyable, int cpu_only, float share, bool probe) {
    BusSplit r;
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, (uint64_t) copyable);
    wr_u64(in.data(), 16, (uint64_t) cpu_only);
    wr_u64(in.data(), 24, f32_bits(share));
    wr_u64(in.data(), 32, probe ? 1 : 0);
    if (!m237_run(in, out, err)) return r;
    r.copies = (int) rd_i64(out.data(), 0);
    r.observe = rd_u64(out.data(), 8) != 0;
#endif
    return r;
}

float blood_update_bus_share(float share, bool bus_busy, uint32_t obs) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, f32_bits(share));
    wr_u64(in.data(), 16, bus_busy ? 1 : 0);
    wr_u64(in.data(), 24, obs);
    if (!m237_run(in, out, err)) return share;
    return un_f32(rd_u64(out.data(), 0));
#else
    (void) share; (void) bus_busy; (void) obs;
    return share;
#endif
}

int blood_bus_regime(int n_tokens) {
#ifdef _WIN32
    std::vector<uint8_t> in(16, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, (uint64_t) n_tokens);
    if (!m237_run(in, out, err)) return 0;
    return (int) rd_i64(out.data(), 0);
#else
    (void) n_tokens;
    return 0;
#endif
}

int blood_adaptive_peer_bus_count(int bus, double link0, double link1) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, (uint64_t) bus);
    wr_u64(in.data(), 16, f64_bits(link0));
    wr_u64(in.data(), 24, f64_bits(link1));
    if (!m237_run(in, out, err)) return 0;
    return (int) rd_i64(out.data(), 0);
#else
    (void) bus; (void) link0; (void) link1;
    return 0;
#endif
}

PeerSplit blood_split_homes(const std::vector<int>& per, const std::vector<double>& weight) {
    PeerSplit r;
#ifdef _WIN32
    const uint64_t n = per.size();
    uint64_t total = 0;
    for (uint64_t i = 0; i < n; ++i) total += (uint64_t)(per[i] > 0 ? per[i] : 0);
    std::vector<uint8_t> in(24 + n * 8 + n * 8, 0), out(16 + n * 8 + total * 16 + n * 24 + 64, 0);
    std::string err;
    wr_u64(in.data(), 0, 6);
    wr_u64(in.data(), 8, n);
    for (uint64_t i = 0; i < n; ++i) wr_u64(in.data(), 16 + i * 8, (uint64_t) per[i]);
    for (uint64_t i = 0; i < n; ++i) wr_u64(in.data(), 16 + n * 8 + i * 8, i < weight.size() ? f64_bits(weight[i]) : 0);
    if (!m237_run(in, out, err)) return r;
    r.per.assign((size_t) n, 0);
    for (uint64_t i = 0; i < n; ++i) r.per[i] = (int) rd_i64(out.data(), 16 + i * 8);
    r.card.assign((size_t) total, 0);
    for (uint64_t i = 0; i < total; ++i) r.card[i] = (uint8_t) (rd_u64(out.data(), 16 + n * 8 + i * 8) & 0xff);
    r.at.assign((size_t) total, 0);
    for (uint64_t i = 0; i < total; ++i) r.at[i] = (int) rd_i64(out.data(), 16 + n * 8 + total * 8 + i * 8);
#endif
    return r;
}

std::vector<int64_t> blood_layer_slots(int64_t per_layer, const std::vector<float>& weights, int64_t lo, int64_t hi) {
    std::vector<int64_t> out;
#ifdef _WIN32
    const uint64_t n = weights.size();
    std::vector<uint8_t> in(40 + n * 8, 0), o(64 + n * 16 + 64, 0);
    std::string err;
    wr_u64(in.data(), 0, 8);
    wr_u64(in.data(), 8, (uint64_t) per_layer);
    wr_u64(in.data(), 16, n);
    wr_u64(in.data(), 24, (uint64_t) lo);
    wr_u64(in.data(), 32, (uint64_t) hi);
    for (uint64_t i = 0; i < n; ++i) wr_u64(in.data(), 40 + i * 8, f32_bits(weights[i]));
    if (!m237_run(in, o, err)) return out;
    out.assign((size_t) n, 0);
    for (uint64_t i = 0; i < n; ++i) out[i] = rd_i64(o.data(), 8 + i * 8);
#endif
    return out;
}

PeerBlocks blood_split_layers(int n_layers, int n_cards) {
    PeerBlocks r;
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(8 + (uint64_t) n_cards * 16 + 64, 0);
    std::string err;
    wr_u64(in.data(), 0, 9);
    wr_u64(in.data(), 8, (uint64_t) n_layers);
    wr_u64(in.data(), 16, (uint64_t) n_cards);
    if (!m237_run(in, out, err)) return r;
    r.lo.assign((size_t) n_cards, 0);
    r.hi.assign((size_t) n_cards, 0);
    for (int c = 0; c < n_cards; ++c) r.lo[c] = (int) rd_i64(out.data(), 8 + (uint64_t) c * 8);
    for (int c = 0; c < n_cards; ++c) r.hi[c] = (int) rd_i64(out.data(), 8 + (uint64_t) n_cards * 8 + (uint64_t) c * 8);
#endif
    return r;
}

}  // namespace basalt::core::m237