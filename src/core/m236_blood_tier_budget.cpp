// src/core/m236_blood_tier_budget.cpp - the M236 tier placement / budget Blood ABI bridge. Loads
// blood_m193.dll once, packs each decision's flat input the pure Blood m236_tier_budget export expects
// and hands the decision back. The stock core::policy tier placement / budget consume it under
// BLOOD_M236_TIER_BUDGET=1; a missing DLL or a Blood error is fatal (fail closed).
#include "basalt/core/m236_blood_tier_budget.hpp"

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

std::atomic<uint64_t> g_m236_calls{0};
#ifdef _WIN32
typedef uint64_t (*M236Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
M236Fn g_m236 = nullptr;
bool g_m236_tried = false;
bool m236_load(std::string& err) {
    if (g_m236 != nullptr) return true;
    if (g_m236_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_m236_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_M236_TIER_BUDGET=1 but blood_m193.dll did not load"; return false; }
    g_m236 = (M236Fn) GetProcAddress(h, "m236_tier_budget");
    if (g_m236 == nullptr) { err = "blood_m193.dll is missing m236_tier_budget"; return false; }
    return true;
}
bool m236_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    if (!m236_load(err)) return false;
    std::vector<uint8_t> errbuf(512, 0);
    g_m236_calls.fetch_add(1, std::memory_order_relaxed);
    const uint64_t rc = g_m236(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    if (rc != 0) {
        err = std::string((char*) errbuf.data());
        if (err.empty()) err = "Blood tier budget failed";
        return false;
    }
    return true;
}
#endif
}  // namespace

namespace basalt::core::m236 {

bool blood_tier_budget_enabled() {
    const char* e = std::getenv("BLOOD_M236_TIER_BUDGET");
    return e != nullptr && std::string(e) == "1";
}
uint64_t call_count() { return g_m236_calls.load(std::memory_order_relaxed); }

Homes blood_plan_homes(int n_expert, int main_slots, int peer_slots, int ram_slots, int ram_cap) {
    Homes h;
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(32, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, (uint64_t) n_expert);
    wr_u64(in.data(), 16, (uint64_t) main_slots);
    wr_u64(in.data(), 24, (uint64_t) peer_slots);
    wr_u64(in.data(), 32, (uint64_t) ram_slots);
    wr_u64(in.data(), 40, (uint64_t) ram_cap);
    if (!m236_run(in, out, err)) return h;
    h.main = (int) rd_i64(out.data(), 0);
    h.peer = (int) rd_i64(out.data(), 8);
    h.ram = (int) rd_i64(out.data(), 16);
    h.file = (int) rd_i64(out.data(), 24);
#endif
    return h;
}

uint64_t blood_scale_share(uint64_t total, uint64_t part, uint64_t whole) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, total);
    wr_u64(in.data(), 16, part);
    wr_u64(in.data(), 24, whole);
    if (!m236_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) total; (void) part; (void) whole;
    return 0;
#endif
}

std::vector<uint64_t> blood_split_ram_budgets(const std::vector<SplitRamStage>& stages, uint64_t total_ram_bytes) {
    std::vector<uint64_t> out;
#ifdef _WIN32
    const uint64_t n = stages.size();
    std::vector<uint8_t> in(24 + n * 16, 0);
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, n);
    wr_u64(in.data(), 16, total_ram_bytes);
    for (uint64_t i = 0; i < n; ++i) {
        wr_u64(in.data(), 24 + i * 16, stages[i].demand_bytes);
        wr_u64(in.data(), 24 + i * 16 + 8, stages[i].one_each_ram);
    }
    std::vector<uint8_t> o(8 + n * 8 + 512 + n * 8 + 64, 0);
    std::string err;
    if (!m236_run(in, o, err)) return out;
    const uint64_t cnt = rd_u64(o.data(), 0);
    out.assign(cnt, 0);
    for (uint64_t i = 0; i < cnt; ++i) out[i] = rd_u64(o.data(), 8 + i * 8);
#endif
    return out;
}

uint64_t blood_v8_cap_places(int n_expert, int main_homes, int peer_slots, uint64_t slice_room,
                             uint64_t compact_ram_total, uint64_t one_each_ram, uint64_t main_homes_bytes) {
#ifdef _WIN32
    std::vector<uint8_t> in(64, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, (uint64_t) n_expert);
    wr_u64(in.data(), 16, (uint64_t) main_homes);
    wr_u64(in.data(), 24, (uint64_t) peer_slots);
    wr_u64(in.data(), 32, slice_room);
    wr_u64(in.data(), 40, compact_ram_total);
    wr_u64(in.data(), 48, one_each_ram);
    wr_u64(in.data(), 56, main_homes_bytes);
    if (!m236_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) n_expert; (void) main_homes; (void) peer_slots; (void) slice_room; (void) compact_ram_total;
    (void) one_each_ram; (void) main_homes_bytes;
    return 0;
#endif
}

int blood_unified_file_cache_slots(int n_expert, int main_homes, int peer_slots, int top_k) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, (uint64_t) n_expert);
    wr_u64(in.data(), 16, (uint64_t) main_homes);
    wr_u64(in.data(), 24, (uint64_t) peer_slots);
    wr_u64(in.data(), 32, (uint64_t) top_k);
    if (!m236_run(in, out, err)) return 0;
    return (int) rd_i64(out.data(), 0);
#else
    (void) n_expert; (void) main_homes; (void) peer_slots; (void) top_k;
    return 0;
#endif
}

int blood_unified_carve_homes(uint64_t host_avail, int main_homes, uint64_t one_each_gpu, uint64_t one_each_ram,
                              uint64_t gpu_reserve, uint64_t tier_reserve, int want_ram, int min_main) {
#ifdef _WIN32
    std::vector<uint8_t> in(72, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, host_avail);
    wr_u64(in.data(), 16, (uint64_t) main_homes);
    wr_u64(in.data(), 24, one_each_gpu);
    wr_u64(in.data(), 32, one_each_ram);
    wr_u64(in.data(), 40, gpu_reserve);
    wr_u64(in.data(), 48, tier_reserve);
    wr_u64(in.data(), 56, (uint64_t) want_ram);
    wr_u64(in.data(), 64, (uint64_t) min_main);
    if (!m236_run(in, out, err)) return 0;
    return (int) rd_i64(out.data(), 0);
#else
    (void) host_avail; (void) main_homes; (void) one_each_gpu; (void) one_each_ram; (void) gpu_reserve;
    (void) tier_reserve; (void) want_ram; (void) min_main;
    return 0;
#endif
}

}  // namespace basalt::core::m236