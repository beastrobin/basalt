// src/core/m230_blood_ram.cpp - the M230 RAM tier policy Blood ABI bridge. Loads blood_m193.dll once,
// packs each policy decision's flat input the pure Blood m230_ram_policy export expects and hands the
// decision back. The stock core::policy helpers consume it under BLOOD_M230_RAM_POLICY=1; a missing DLL
// or a Blood error is fatal (fail closed).
#include "basalt/core/m230_blood_ram.hpp"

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

std::atomic<uint64_t> g_m230_calls{0};
#ifdef _WIN32
typedef uint64_t (*M230Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
M230Fn g_m230 = nullptr;
bool g_m230_tried = false;
bool m230_load(std::string& err) {
    if (g_m230 != nullptr) return true;
    if (g_m230_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_m230_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_M230_RAM_POLICY=1 but blood_m193.dll did not load"; return false; }
    g_m230 = (M230Fn) GetProcAddress(h, "m230_ram_policy");
    if (g_m230 == nullptr) { err = "blood_m193.dll is missing m230_ram_policy"; return false; }
    return true;
}
bool m230_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    if (!m230_load(err)) return false;
    std::vector<uint8_t> errbuf(512, 0);
    g_m230_calls.fetch_add(1, std::memory_order_relaxed);
    const uint64_t rc = g_m230(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    if (rc != 0) {
        err = std::string((char*) errbuf.data());
        if (err.empty()) err = "Blood RAM policy failed";
        return false;
    }
    return true;
}
// pack the mode 1/2/3 input (class_caps, all_layer, off_gpu, held, want_spare).
void pack_ram_class(std::vector<uint8_t>& in, uint64_t mode, const std::vector<uint64_t>& class_caps,
                    const std::vector<uint64_t>& all_layer, const std::vector<uint64_t>& off_gpu,
                    const std::vector<uint64_t>& held, bool want_spare) {
    wr_u64(in.data(), 0, mode);
    wr_u64(in.data(), 8, class_caps.size());
    wr_u64(in.data(), 16, all_layer.size());
    wr_u64(in.data(), 24, off_gpu.size());
    wr_u64(in.data(), 32, held.size());
    wr_u64(in.data(), 40, want_spare ? 1 : 0);
    size_t p = 48;
    for (auto v : class_caps) wr_u64(in.data(), p, v), p += 8;
    for (auto v : all_layer) wr_u64(in.data(), p, v), p += 8;
    for (auto v : off_gpu) wr_u64(in.data(), p, v), p += 8;
    for (auto v : held) wr_u64(in.data(), p, v), p += 8;
}
#endif
}  // namespace

namespace basalt::core::m230 {

bool blood_ram_policy_enabled() {
    const char* e = std::getenv("BLOOD_M230_RAM_POLICY");
    return e != nullptr && std::string(e) == "1";
}
uint64_t call_count() { return g_m230_calls.load(std::memory_order_relaxed); }

std::vector<uint64_t> blood_least_waste_classes(const std::vector<std::pair<uint64_t, uint64_t>>& sizes,
                                                size_t max_classes) {
    std::vector<uint64_t> caps;
#ifdef _WIN32
    std::vector<uint8_t> in(24 + sizes.size() * 16, 0);
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, sizes.size());
    wr_u64(in.data(), 16, max_classes);
    for (size_t i = 0; i < sizes.size(); ++i) {
        wr_u64(in.data(), 24 + i * 16, sizes[i].first);
        wr_u64(in.data(), 24 + i * 16 + 8, sizes[i].second);
    }
    std::vector<uint8_t> out(16384 + max_classes * sizes.size() * 16 + (sizes.size() + 1) * 16 + 8192, 0);   // caps + the DP's scratch (n/b/best/from)
    std::string err;
    if (!m230_run(in, out, err)) return caps;
    const uint64_t n = rd_u64(out.data(), 0);
    caps.assign(n, 0);
    for (uint64_t i = 0; i < n; ++i) caps[i] = rd_u64(out.data(), 8 + i * 8);
#endif
    return caps;
}

std::vector<size_t> blood_compute_ram_class_counts(const std::vector<uint64_t>& class_caps,
                                                   const std::vector<uint64_t>& all_layer_bytes,
                                                   const std::vector<uint64_t>& off_gpu_bytes,
                                                   const std::vector<uint64_t>& held_bytes) {
    std::vector<size_t> counts;
#ifdef _WIN32
    std::vector<uint8_t> in(48 + (class_caps.size() + all_layer_bytes.size() + off_gpu_bytes.size() +
                                  held_bytes.size()) * 8, 0);
    pack_ram_class(in, 1, class_caps, all_layer_bytes, off_gpu_bytes, held_bytes, false);
    std::vector<uint8_t> out(512 + class_caps.size() * 16 + 64, 0);
    std::string err;
    if (!m230_run(in, out, err)) return counts;
    const uint64_t n = rd_u64(out.data(), 0);
    counts.assign(n, 0);
    for (uint64_t i = 0; i < n; ++i) counts[i] = (size_t) rd_u64(out.data(), 8 + i * 8);
#endif
    return counts;
}

uint64_t blood_tiered_class_span_bytes(const std::vector<uint64_t>& class_caps,
                                       const std::vector<uint64_t>& all_layer_bytes,
                                       const std::vector<uint64_t>& off_gpu_bytes,
                                       const std::vector<uint64_t>& held_bytes, bool want_spare) {
#ifdef _WIN32
    std::vector<uint8_t> in(48 + (class_caps.size() + all_layer_bytes.size() + off_gpu_bytes.size() +
                                  held_bytes.size()) * 8, 0);
    pack_ram_class(in, 2, class_caps, all_layer_bytes, off_gpu_bytes, held_bytes, want_spare);
    std::vector<uint8_t> out(512 + class_caps.size() * 8 + 64, 0);
    std::string err;
    if (!m230_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) class_caps; (void) all_layer_bytes; (void) off_gpu_bytes; (void) held_bytes; (void) want_spare;
    return 0;
#endif
}

RamClassPlan blood_plan_ram_class_slots(const std::vector<uint64_t>& class_caps,
                                        const std::vector<uint64_t>& all_layer_bytes,
                                        const std::vector<uint64_t>& off_gpu_bytes,
                                        const std::vector<uint64_t>& held_bytes, bool want_spare) {
    RamClassPlan plan;
#ifdef _WIN32
    std::vector<uint8_t> in(48 + (class_caps.size() + all_layer_bytes.size() + off_gpu_bytes.size() +
                                  held_bytes.size()) * 8, 0);
    pack_ram_class(in, 3, class_caps, all_layer_bytes, off_gpu_bytes, held_bytes, want_spare);
    std::vector<uint8_t> out(512 + class_caps.size() * 8 + (held_bytes.size() + 1) * 8 + 64, 0);
    std::string err;
    if (!m230_run(in, out, err)) return plan;
    const uint64_t n = rd_u64(out.data(), 0);
    plan.total_bytes = rd_u64(out.data(), 8);
    plan.slot_caps.assign(n, 0);
    for (uint64_t i = 0; i < n; ++i) plan.slot_caps[i] = rd_u64(out.data(), 16 + i * 8);
#endif
    return plan;
}

size_t blood_pick_tightest_place(const std::vector<int32_t>& places, uint64_t need_bytes,
                                 const std::vector<uint64_t>& caps_table) {
#ifdef _WIN32
    std::vector<uint8_t> in(32 + places.size() * 8 + caps_table.size() * 8, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, places.size());
    wr_u64(in.data(), 16, need_bytes);
    wr_u64(in.data(), 24, caps_table.size());
    for (size_t i = 0; i < places.size(); ++i) wr_u64(in.data(), 32 + i * 8, (uint64_t) places[i]);
    for (size_t i = 0; i < caps_table.size(); ++i) wr_u64(in.data(), 32 + places.size() * 8 + i * 8, caps_table[i]);
    if (!m230_run(in, out, err)) return places.size();
    return (size_t) rd_u64(out.data(), 0);
#else
    (void) places; (void) need_bytes; (void) caps_table;
    return 0;
#endif
}

int blood_pick_fitting_victim(const std::vector<int32_t>& idx, const std::vector<uint64_t>& used,
                              const std::vector<int32_t>& busy, uint64_t need_bytes,
                              const std::vector<uint64_t>& caps_table) {
#ifdef _WIN32
    std::vector<uint8_t> in(40 + idx.size() * 8 + idx.size() * 8 + busy.size() * 8 + caps_table.size() * 8, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, idx.size());
    wr_u64(in.data(), 16, busy.size());
    wr_u64(in.data(), 24, need_bytes);
    wr_u64(in.data(), 32, caps_table.size());
    size_t p = 40;
    for (auto v : idx) wr_u64(in.data(), p, (uint64_t) v), p += 8;
    for (auto v : used) wr_u64(in.data(), p, v), p += 8;
    for (auto v : busy) wr_u64(in.data(), p, (uint64_t) v), p += 8;
    for (auto v : caps_table) wr_u64(in.data(), p, v), p += 8;
    std::vector<uint8_t> out(16, 0);
    if (!m230_run(in, out, err)) return -1;
    return (int) rd_i64(out.data(), 0);
#else
    (void) idx; (void) used; (void) busy; (void) need_bytes; (void) caps_table;
    return -1;
#endif
}

}  // namespace basalt::core::m230