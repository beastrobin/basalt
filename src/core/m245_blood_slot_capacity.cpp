// src/core/m245_blood_slot_capacity.cpp - the M245 slot / home capacity sizing Blood ABI bridge. Loads
// blood_m193.dll once, packs each decision's flat input the pure Blood m245_slot_capacity export expects
// and hands the decision back. The stock core::policy slot capacity sizing consumes it under
// BLOOD_M245_SLOT_CAPACITY=1; a missing DLL or a Blood error is fatal (fail closed). Floats are packed
// as their IEEE bits (f64 in a u64).
#include "basalt/core/m245_blood_slot_capacity.hpp"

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
double f64_from_bits(uint64_t b) { double d = 0; memcpy(&d, &b, 8); return d; }

std::atomic<uint64_t> g_m245_calls{0};
#ifdef _WIN32
typedef uint64_t (*M245Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
M245Fn g_m245 = nullptr;
bool g_m245_tried = false;
bool m245_load(std::string& err) {
    if (g_m245 != nullptr) return true;
    if (g_m245_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_m245_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_M245_SLOT_CAPACITY=1 but blood_m193.dll did not load"; return false; }
    g_m245 = (M245Fn) GetProcAddress(h, "m245_slot_capacity");
    if (g_m245 == nullptr) { err = "blood_m193.dll is missing m245_slot_capacity"; return false; }
    return true;
}
bool m245_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    if (!m245_load(err)) return false;
    std::vector<uint8_t> errbuf(512, 0);
    g_m245_calls.fetch_add(1, std::memory_order_relaxed);
    const uint64_t rc = g_m245(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    if (rc != 0) {
        err = std::string((char*) errbuf.data());
        if (err.empty()) err = "Blood slot capacity policy failed";
        return false;
    }
    return true;
}
#endif
}  // namespace

namespace basalt::core::m245 {

bool blood_slot_capacity_enabled() {
    const char* e = std::getenv("BLOOD_M245_SLOT_CAPACITY");
    return e != nullptr && std::string(e) == "1";
}
uint64_t call_count() { return g_m245_calls.load(std::memory_order_relaxed); }

uint64_t blood_split_ram_share(uint64_t whole_room, int n_layers, int total_layers) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, whole_room);
    wr_u64(in.data(), 16, (uint64_t) n_layers);
    wr_u64(in.data(), 24, (uint64_t) total_layers);
    if (!m245_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) whole_room; (void) n_layers; (void) total_layers; return 0;
#endif
}

double blood_peer_stripe_share(double main_gbps, double peer_gbps, bool uniform) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, f64_bits(main_gbps));
    wr_u64(in.data(), 16, f64_bits(peer_gbps));
    wr_u64(in.data(), 24, uniform ? 1 : 0);
    if (!m245_run(in, out, err)) return 0.0;
    return f64_from_bits(rd_u64(out.data(), 0));
#else
    (void) main_gbps; (void) peer_gbps; (void) uniform; return 0.0;
#endif
}

int64_t blood_slots_beside(uint64_t free_bytes, uint64_t keep, uint64_t one_each, int64_t most) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, free_bytes);
    wr_u64(in.data(), 16, keep);
    wr_u64(in.data(), 24, one_each);
    wr_u64(in.data(), 32, (uint64_t) most);
    if (!m245_run(in, out, err)) return 0;
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) free_bytes; (void) keep; (void) one_each; (void) most; return 0;
#endif
}

int64_t blood_homes_beside(uint64_t free_bytes, uint64_t keep, uint64_t one_each, uint64_t per_off, int64_t most) {
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, free_bytes);
    wr_u64(in.data(), 16, keep);
    wr_u64(in.data(), 24, one_each);
    wr_u64(in.data(), 32, per_off);
    wr_u64(in.data(), 40, (uint64_t) most);
    if (!m245_run(in, out, err)) return 0;
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) free_bytes; (void) keep; (void) one_each; (void) per_off; (void) most; return 0;
#endif
}

int64_t blood_grow_slots(uint64_t free_bytes, uint64_t room, uint64_t floor, uint64_t one_each, int64_t per_layer,
                         int n_expert, int64_t cap) {
#ifdef _WIN32
    std::vector<uint8_t> in(64, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, free_bytes);
    wr_u64(in.data(), 16, room);
    wr_u64(in.data(), 24, floor);
    wr_u64(in.data(), 32, one_each);
    wr_u64(in.data(), 40, (uint64_t) per_layer);
    wr_u64(in.data(), 48, (uint64_t) n_expert);
    wr_u64(in.data(), 56, (uint64_t) cap);
    if (!m245_run(in, out, err)) return 0;
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) free_bytes; (void) room; (void) floor; (void) one_each; (void) per_layer; (void) n_expert; (void) cap;
    return 0;
#endif
}

uint64_t blood_kv_floor_credit(uint64_t floor_bytes, uint64_t one_conv, uint64_t caches, uint64_t beside,
                               uint64_t modules) {
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, floor_bytes);
    wr_u64(in.data(), 16, one_conv);
    wr_u64(in.data(), 24, caches);
    wr_u64(in.data(), 32, beside);
    wr_u64(in.data(), 40, modules);
    if (!m245_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) floor_bytes; (void) one_conv; (void) caches; (void) beside; (void) modules; return 0;
#endif
}

int64_t blood_reclaim_slots(uint64_t free_bytes, uint64_t room, uint64_t floor, uint64_t one_each, int64_t lent) {
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 6);
    wr_u64(in.data(), 8, free_bytes);
    wr_u64(in.data(), 16, room);
    wr_u64(in.data(), 24, floor);
    wr_u64(in.data(), 32, one_each);
    wr_u64(in.data(), 40, (uint64_t) lent);
    if (!m245_run(in, out, err)) return 0;
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) free_bytes; (void) room; (void) floor; (void) one_each; (void) lent; return 0;
#endif
}

std::vector<int> blood_split_counts(int homes, const std::vector<uint64_t>& block_unit, uint64_t all_unit) {
#ifdef _WIN32
    const uint64_t n = block_unit.size();
    std::vector<uint8_t> in(32 + n * 8, 0), out(n * 8 ? n * 8 : 1, 0);
    std::string err;
    wr_u64(in.data(), 0, 7);
    wr_u64(in.data(), 8, (uint64_t) homes);
    wr_u64(in.data(), 16, n);
    wr_u64(in.data(), 24, all_unit);
    for (uint64_t c = 0; c < n; ++c) wr_u64(in.data(), 32 + c * 8, block_unit[c]);
    if (!m245_run(in, out, err)) return {};
    std::vector<int> per(n);
    for (uint64_t c = 0; c < n; ++c) per[c] = (int) rd_u64(out.data(), c * 8);
    return per;
#else
    (void) homes; (void) block_unit; (void) all_unit; return {};
#endif
}

uint64_t blood_slot_state_room(uint64_t slot, int slots, bool frozen) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 8);
    wr_u64(in.data(), 8, slot);
    wr_u64(in.data(), 16, (uint64_t) slots);
    wr_u64(in.data(), 24, frozen ? 1 : 0);
    if (!m245_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) slot; (void) slots; (void) frozen; return 0;
#endif
}

}  // namespace basalt::core::m245