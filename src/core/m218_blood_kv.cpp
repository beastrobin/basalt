// src/core/m218_blood_kv.cpp - the M218 KV floor capacity-policy Blood ABI bridge. Loads
// blood_m193.dll once, evaluates the plan's conv(p) page mapping (and first(p) when it has one) into
// a conv[0..context] table (and a first table), packs the flat input the pure Blood m218_kv_floor
// export expects, and hands the policy result back. The stock KV floor code consumes it under
// BLOOD_M218_KV_FLOOR=1; a missing DLL or a Blood parse error is fatal (fail closed).
#include "basalt/core/m218_blood_kv.hpp"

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

using namespace basalt::core;

namespace {
void wr_u64(uint8_t* b, size_t off, uint64_t v) { memcpy(b + off, &v, 8); }
uint64_t rd_u64(const uint8_t* b, size_t off) { uint64_t v = 0; memcpy(&v, b + off, 8); return v; }
int64_t rd_i64(const uint8_t* b, size_t off) { int64_t v = 0; memcpy(&v, b + off, 8); return v; }

// the conv[0..context] table: the plan's conv(p) page mapping evaluated at every position.
void conv_table(const KvFloorPlan& plan, std::vector<uint64_t>& conv, std::vector<uint64_t>& first) {
    const int64_t context = plan.context;
    conv.assign((size_t) context + 1, 0);
    for (int64_t p = 0; p <= context; ++p) conv[(size_t) p] = plan.conv(p);
    if (plan.first) {
        first.assign((size_t) context + 1, 0);
        for (int64_t p = 0; p <= context; ++p) first[(size_t) p] = plan.first(p);
    } else {
        first.clear();
    }
}

std::atomic<uint64_t> g_m218_calls{0};
#ifdef _WIN32
typedef uint64_t (*M218Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
M218Fn g_m218 = nullptr;
bool g_m218_tried = false;
bool m218_load(std::string& err) {
    if (g_m218 != nullptr) return true;
    if (g_m218_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_m218_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_M218_KV_FLOOR=1 but blood_m193.dll did not load"; return false; }
    g_m218 = (M218Fn) GetProcAddress(h, "m218_kv_floor");
    if (g_m218 == nullptr) { err = "blood_m193.dll is missing m218_kv_floor"; return false; }
    return true;
}
// run the Blood export; false + err on a Blood error (fail closed). Blood's err text is propagated
// even on a zero return code (the parse reports a bad value that way).
bool m218_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    if (!m218_load(err)) return false;
    std::vector<uint8_t> errbuf(512, 0);
    g_m218_calls.fetch_add(1, std::memory_order_relaxed);
    const uint64_t rc = g_m218(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    const std::string berr = std::string((char*) errbuf.data());
    if (rc != 0) {
        err = berr.empty() ? "Blood KV floor policy failed" : berr;
        return false;
    }
    if (!berr.empty()) err = berr;
    return true;
}
#endif
}  // namespace

namespace basalt::core::m218 {

bool blood_kv_enabled() {
    const char* e = std::getenv("BLOOD_M218_KV_FLOOR");
    return e != nullptr && std::string(e) == "1";
}
uint64_t call_count() { return g_m218_calls.load(std::memory_order_relaxed); }

bool blood_kv_parse(const std::string& v, int64_t& floor, std::string& err) {
#ifdef _WIN32
    std::vector<uint8_t> in(16 + v.size(), 0);
    wr_u64(in.data(), 0, 0);                       // mode 0 (parse)
    wr_u64(in.data(), 8, v.size());
    if (!v.empty()) memcpy(in.data() + 16, v.data(), v.size());
    std::vector<uint8_t> out(16, 0);
    if (!m218_run(in, out, err)) return false;
    const uint64_t ok = rd_u64(out.data(), 8);
    if (!ok) return false;          // err already carries Blood's refusal text (the stock wording)
    floor = rd_i64(out.data(), 0);
    return true;
#else
    (void) v; (void) floor;
    err = "BLOOD_M218_KV_FLOOR=1 but this build has no blood_m193.dll";
    return false;
#endif
}

uint64_t blood_kv_bytes(const KvFloorPlan& plan, int64_t floor) {
#ifdef _WIN32
    std::vector<uint64_t> conv, first;
    conv_table(plan, conv, first);
    const uint64_t n_conv = conv.size();
    const bool has_first = !first.empty();
    std::vector<uint8_t> in(40 + n_conv * 8 + (has_first ? n_conv * 8 : 0), 0);
    wr_u64(in.data(), 0, 1);                        // mode 1 (bytes)
    wr_u64(in.data(), 8, (uint64_t) plan.slots);
    wr_u64(in.data(), 16, (uint64_t) plan.context);
    wr_u64(in.data(), 24, has_first ? 1 : 0);
    wr_u64(in.data(), 32, (uint64_t) floor);
    memcpy(in.data() + 40, conv.data(), (size_t) n_conv * 8);
    if (has_first) memcpy(in.data() + 40 + n_conv * 8, first.data(), (size_t) n_conv * 8);
    std::vector<uint8_t> out(16, 0);
    std::string err;
    if (!m218_run(in, out, err)) return 0;          // fail closed: a Blood error holds no bytes
    return rd_u64(out.data(), 0);
#else
    (void) plan; (void) floor;
    return 0;
#endif
}

int64_t blood_kv_fit(const KvFloorPlan& plan, uint64_t room) {
#ifdef _WIN32
    std::vector<uint64_t> conv, first;
    conv_table(plan, conv, first);
    const uint64_t n_conv = conv.size();
    const bool has_first = !first.empty();
    std::vector<uint8_t> in(40 + n_conv * 8 + (has_first ? n_conv * 8 : 0), 0);
    wr_u64(in.data(), 0, 2);                        // mode 2 (fit)
    wr_u64(in.data(), 8, (uint64_t) plan.slots);
    wr_u64(in.data(), 16, (uint64_t) plan.context);
    wr_u64(in.data(), 24, has_first ? 1 : 0);
    wr_u64(in.data(), 32, room);
    memcpy(in.data() + 40, conv.data(), (size_t) n_conv * 8);
    if (has_first) memcpy(in.data() + 40 + n_conv * 8, first.data(), (size_t) n_conv * 8);
    std::vector<uint8_t> out(16, 0);
    std::string err;
    if (!m218_run(in, out, err)) return 0;          // fail closed
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) plan; (void) room;
    return 0;
#endif
}

uint64_t blood_kv_room(uint64_t budget, uint64_t free, uint64_t after) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0);
    wr_u64(in.data(), 0, 3);                        // mode 3 (room)
    wr_u64(in.data(), 8, budget);
    wr_u64(in.data(), 16, free);
    wr_u64(in.data(), 24, after);
    std::vector<uint8_t> out(16, 0);
    std::string err;
    if (!m218_run(in, out, err)) return 0;          // fail closed
    return rd_u64(out.data(), 0);
#else
    (void) budget; (void) free; (void) after;
    return 0;
#endif
}

std::string blood_kv_refusal(int64_t floor, const std::vector<KvFloorCard>& cards) {
#ifdef _WIN32
    // pack the cards: each is [label_len][label bytes][slots][context][has_first][room][conv table][first table].
    std::vector<uint8_t> in;
    {
        size_t sz = 24;
        std::vector<std::vector<uint64_t>> convs(cards.size()), firsts(cards.size());
        for (size_t i = 0; i < cards.size(); ++i) {
            conv_table(cards[i].plan, convs[i], firsts[i]);
            sz += 8 + cards[i].label.size() + 8 * 4 + convs[i].size() * 8 + (firsts[i].empty() ? 0 : firsts[i].size() * 8);
        }
        in.assign(sz, 0);
        wr_u64(in.data(), 0, 4);                    // mode 4 (refusal)
        wr_u64(in.data(), 8, (uint64_t) floor);
        wr_u64(in.data(), 16, cards.size());
        uint64_t p = 24;
        for (size_t i = 0; i < cards.size(); ++i) {
            wr_u64(in.data(), p, cards[i].label.size()); p += 8;
            if (!cards[i].label.empty()) memcpy(in.data() + p, cards[i].label.data(), cards[i].label.size());
            p += cards[i].label.size();
            wr_u64(in.data(), p, (uint64_t) cards[i].plan.slots); p += 8;
            wr_u64(in.data(), p, (uint64_t) cards[i].plan.context); p += 8;
            wr_u64(in.data(), p, firsts[i].empty() ? 0 : 1); p += 8;
            wr_u64(in.data(), p, cards[i].room); p += 8;
            memcpy(in.data() + p, convs[i].data(), convs[i].size() * 8); p += convs[i].size() * 8;
            if (!firsts[i].empty()) { memcpy(in.data() + p, firsts[i].data(), firsts[i].size() * 8); p += firsts[i].size() * 8; }
        }
    }
    std::vector<uint8_t> out(1 << 16, 0);
    std::string err;
    if (!m218_run(in, out, err)) return std::string();   // fail closed: no refusal text
    const uint64_t len = rd_u64(out.data(), 0);
    if (len == 0) return std::string();
    return std::string((char*) out.data() + 16, (size_t) len);
#else
    (void) floor; (void) cards;
    return std::string();
#endif
}

}  // namespace basalt::core::m218