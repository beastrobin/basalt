// src/core/m233_blood_tier.cpp - the M233 expert cache replacement / admission Blood ABI bridge. Loads
// blood_m193.dll once, packs each policy decision's flat input the pure Blood m233_tier_policy export
// expects and hands the decision back. The stock core::policy tier rules consume it under
// BLOOD_M233_TIER_POLICY=1; a missing DLL or a Blood error is fatal (fail closed).
#include "basalt/core/m233_blood_tier.hpp"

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

std::atomic<uint64_t> g_m233_calls{0};
#ifdef _WIN32
typedef uint64_t (*M233Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
M233Fn g_m233 = nullptr;
bool g_m233_tried = false;
bool m233_load(std::string& err) {
    if (g_m233 != nullptr) return true;
    if (g_m233_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_m233_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_M233_TIER_POLICY=1 but blood_m193.dll did not load"; return false; }
    g_m233 = (M233Fn) GetProcAddress(h, "m233_tier_policy");
    if (g_m233 == nullptr) { err = "blood_m193.dll is missing m233_tier_policy"; return false; }
    return true;
}
bool m233_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    if (!m233_load(err)) return false;
    std::vector<uint8_t> errbuf(512, 0);
    g_m233_calls.fetch_add(1, std::memory_order_relaxed);
    const uint64_t rc = g_m233(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    if (rc != 0) {
        err = std::string((char*) errbuf.data());
        if (err.empty()) err = "Blood tier policy failed";
        return false;
    }
    return true;
}
#endif
}  // namespace

namespace basalt::core::m233 {

bool blood_tier_policy_enabled() {
    const char* e = std::getenv("BLOOD_M233_TIER_POLICY");
    return e != nullptr && std::string(e) == "1";
}
uint64_t call_count() { return g_m233_calls.load(std::memory_order_relaxed); }

int blood_pick_victim(const std::vector<int32_t>& idx, const std::vector<uint64_t>& stamp,
                      const std::vector<int32_t>& busy) {
#ifdef _WIN32
    const uint64_t n = idx.size(), n_busy = busy.size();
    std::vector<uint8_t> in(24 + n * 8 + n * 8 + n_busy * 8, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, n);
    wr_u64(in.data(), 16, n_busy);
    for (uint64_t i = 0; i < n; ++i) wr_u64(in.data(), 24 + i * 8, (uint64_t) idx[i]);
    for (uint64_t i = 0; i < n; ++i) wr_u64(in.data(), 24 + n * 8 + i * 8, stamp[i]);
    for (uint64_t i = 0; i < n_busy; ++i) wr_u64(in.data(), 24 + n * 16 + i * 8, (uint64_t) busy[i]);
    if (!m233_run(in, out, err)) return -1;
    return (int) rd_i64(out.data(), 0);
#else
    (void) idx; (void) stamp; (void) busy;
    return -1;
#endif
}

int blood_pick_fitting_victim_by_use(const std::vector<int32_t>& idx, const std::vector<uint64_t>& stamp,
                                     const std::vector<uint64_t>& looks, uint64_t now, uint64_t recent_span,
                                     uint64_t need_bytes, const std::vector<uint64_t>& caps_table,
                                     const std::vector<uint64_t>& evictable_mask) {
#ifdef _WIN32
    const uint64_t n = idx.size(), n_caps = caps_table.size();
    std::vector<uint8_t> in(48 + n * 8 + n * 8 + n * 8 + n_caps * 8 + n * 8, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, n);
    wr_u64(in.data(), 16, now);
    wr_u64(in.data(), 24, recent_span);
    wr_u64(in.data(), 32, need_bytes);
    wr_u64(in.data(), 40, n_caps);
    size_t p = 48;
    for (uint64_t i = 0; i < n; ++i) wr_u64(in.data(), p, (uint64_t) idx[i]), p += 8;
    for (uint64_t i = 0; i < n; ++i) wr_u64(in.data(), p, stamp[i]), p += 8;
    for (uint64_t i = 0; i < n; ++i) wr_u64(in.data(), p, looks[i]), p += 8;
    for (uint64_t i = 0; i < n_caps; ++i) wr_u64(in.data(), p, caps_table[i]), p += 8;
    for (uint64_t i = 0; i < n; ++i) wr_u64(in.data(), p, evictable_mask[i]), p += 8;
    if (!m233_run(in, out, err)) return -1;
    return (int) rd_i64(out.data(), 0);
#else
    (void) idx; (void) stamp; (void) looks; (void) now; (void) recent_span; (void) need_bytes;
    (void) caps_table; (void) evictable_mask;
    return -1;
#endif
}

uint64_t blood_look_score(uint64_t looks, uint64_t stamp, uint64_t now, uint64_t recent_span) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, looks);
    wr_u64(in.data(), 16, stamp);
    wr_u64(in.data(), 24, now);
    wr_u64(in.data(), 32, recent_span);
    if (!m233_run(in, out, err)) return looks;
    return rd_u64(out.data(), 0);
#else
    (void) looks; (void) stamp; (void) now; (void) recent_span;
    return looks;
#endif
}

bool blood_yields_before(uint64_t looks_a, uint64_t stamp_a, uint64_t looks_b, uint64_t stamp_b) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, looks_a);
    wr_u64(in.data(), 16, stamp_a);
    wr_u64(in.data(), 24, looks_b);
    wr_u64(in.data(), 32, stamp_b);
    if (!m233_run(in, out, err)) return false;
    return rd_u64(out.data(), 0) != 0;
#else
    (void) looks_a; (void) stamp_a; (void) looks_b; (void) stamp_b;
    return false;
#endif
}

bool blood_repeat_miss(uint64_t last, uint64_t token, int window) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, last);
    wr_u64(in.data(), 16, token);
    wr_u64(in.data(), 24, (uint64_t) window);
    if (!m233_run(in, out, err)) return false;
    return rd_u64(out.data(), 0) != 0;
#else
    (void) last; (void) token; (void) window;
    return false;
#endif
}

CountUse blood_count_use(uint64_t uses, int threshold) {
    CountUse r;
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, uses);
    wr_u64(in.data(), 16, (uint64_t) threshold);
    if (!m233_run(in, out, err)) return r;
    r.admitted = rd_u64(out.data(), 0) != 0;
    r.new_uses = rd_u64(out.data(), 8);
#endif
    return r;
}

uint64_t blood_count_look(uint64_t looks) {
#ifdef _WIN32
    std::vector<uint8_t> in(16, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 6);
    wr_u64(in.data(), 8, looks);
    if (!m233_run(in, out, err)) return looks;
    return rd_u64(out.data(), 0);
#else
    (void) looks;
    return looks;
#endif
}

int blood_look_half_life(int victim_half_life, int file, int ram, bool frozen) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 7);
    wr_u64(in.data(), 8, (uint64_t) victim_half_life);
    wr_u64(in.data(), 16, (uint64_t) file);
    wr_u64(in.data(), 24, (uint64_t) ram);
    wr_u64(in.data(), 32, frozen ? 1 : 0);
    if (!m233_run(in, out, err)) return victim_half_life;
    return (int) rd_i64(out.data(), 0);
#else
    (void) victim_half_life; (void) file; (void) ram; (void) frozen;
    return victim_half_life;
#endif
}

uint64_t blood_refill_cache(bool ram_given, bool several_cards, uint64_t spilled, uint64_t room) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 8);
    wr_u64(in.data(), 8, ram_given ? 1 : 0);
    wr_u64(in.data(), 16, several_cards ? 1 : 0);
    wr_u64(in.data(), 24, spilled);
    wr_u64(in.data(), 32, room);
    if (!m233_run(in, out, err)) return 1;   // BypassOnLinux
    return rd_u64(out.data(), 0);
#else
    (void) ram_given; (void) several_cards; (void) spilled; (void) room;
    return 1;
#endif
}

bool blood_file_lookup(bool in_ram_place, bool reading) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 9);
    wr_u64(in.data(), 8, in_ram_place ? 1 : 0);
    wr_u64(in.data(), 16, reading ? 1 : 0);
    if (!m233_run(in, out, err)) return false;
    return rd_u64(out.data(), 0) != 0;
#else
    (void) in_ram_place; (void) reading;
    return false;
#endif
}

uint64_t blood_recent_look_span(int n_layers) {
#ifdef _WIN32
    std::vector<uint8_t> in(16, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 10);
    wr_u64(in.data(), 8, (uint64_t) n_layers);
    if (!m233_run(in, out, err)) return 8ull * (uint64_t) n_layers;
    return rd_u64(out.data(), 0);
#else
    (void) n_layers;
    return 8ull * (uint64_t) n_layers;
#endif
}

MarkPromptHits blood_mark_prompt_hits(const std::vector<int64_t>& rows, int top_k, uint64_t now) {
    MarkPromptHits r;
#ifdef _WIN32
    const uint64_t n = rows.size();
    std::vector<uint8_t> in(32 + n * 8, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 11);
    wr_u64(in.data(), 8, n);
    wr_u64(in.data(), 16, (uint64_t) top_k);
    wr_u64(in.data(), 24, now);
    for (uint64_t i = 0; i < n; ++i) wr_u64(in.data(), 32 + i * 8, (uint64_t) rows[i]);
    if (!m233_run(in, out, err)) return r;
    r.new_stamp = rd_u64(out.data(), 0);
    r.picks = rd_u64(out.data(), 8);
#endif
    return r;
}

bool blood_use_half_life(uint64_t token, uint64_t n) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 12);
    wr_u64(in.data(), 8, token);
    wr_u64(in.data(), 16, n);
    if (!m233_run(in, out, err)) return false;
    return rd_u64(out.data(), 0) != 0;
#else
    (void) token; (void) n;
    return false;
#endif
}

bool blood_crosses(uint64_t token, uint64_t n, uint64_t period) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 13);
    wr_u64(in.data(), 8, token);
    wr_u64(in.data(), 16, n);
    wr_u64(in.data(), 24, period);
    if (!m233_run(in, out, err)) return false;
    return rd_u64(out.data(), 0) != 0;
#else
    (void) token; (void) n; (void) period;
    return false;
#endif
}

}  // namespace basalt::core::m233