// src/core/mf30_museglimmer_split_routing.cpp - the MF30 MuseGlimmer split host routing and split decision Blood ABI
// bridge. Loads blood_m193.dll once, packs each mode's flat input the pure Blood mf30_museglimmer_split_routing export
// expects and hands the decision back. The stock museglimmer split.cpp CardCut::card_of + split.hpp CardCut dims /
// split_stage / split_auto_cut + split.cpp split_spec_of fixed/room + split_run.hpp launch_split consume it under
// BLOOD_MF30_MUSEGLIMMER_SPLIT_ROUTING=1; a missing DLL or a Blood error falls back to stock (safe).
#include "basalt/core/mf30_museglimmer_split_routing.hpp"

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

std::atomic<uint64_t> g_mf30_calls{0};
thread_local basalt::core::mf30::Mf30Status g_mf30_status = basalt::core::mf30::Mf30Status::Ok;

#ifdef _WIN32
typedef uint64_t (*Mf30Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
Mf30Fn g_mf30 = nullptr;
bool g_mf30_tried = false;
bool mf30_load(std::string& err) {
    if (g_mf30 != nullptr) return true;
    if (g_mf30_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_mf30_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_MF30_MUSEGLIMMER_SPLIT_ROUTING=1 but blood_m193.dll did not load"; return false; }
    g_mf30 = (Mf30Fn) GetProcAddress(h, "mf30_museglimmer_split_routing");
    if (g_mf30 == nullptr) { err = "blood_m193.dll is missing mf30_museglimmer_split_routing"; return false; }
    return true;
}
bool mf30_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    using basalt::core::mf30::Mf30Status;
    if (!mf30_load(err)) { g_mf30_status = Mf30Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_mf30(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_mf30_status = Mf30Status::Exc; err = "Blood mf30 dispatch threw"; return false;
    }
    if (rc == 0) {
        g_mf30_status = Mf30Status::Ok;
        g_mf30_calls.fetch_add(1, std::memory_order_relaxed);   // count only success (Ok).
        return true;
    }
    err.assign((char*) errbuf.data());
    if (rc == 2) {   // typed unsupported: stock fallback, NOT counted as success.
        if (err.empty()) err = "Blood mf30 typed unsupported";
        g_mf30_status = Mf30Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood mf30 plan failed";
    g_mf30_status = Mf30Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::mf30 {

bool blood_mf30_enabled() {
    const char* e = std::getenv("BLOOD_MF30_MUSEGLIMMER_SPLIT_ROUTING");
    return e != nullptr && std::string(e) == "1";
}
Mf30Status last_status() { return g_mf30_status; }
uint64_t call_count() { return g_mf30_calls.load(std::memory_order_relaxed); }

uint64_t blood_card_of(int64_t l, int64_t n_cards, int64_t first0, int64_t first1, int64_t first2, int64_t first3) {
#ifdef _WIN32
    std::vector<uint8_t> in(56, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, (uint64_t) l);
    wr_u64(in.data(), 16, (uint64_t) n_cards);
    wr_u64(in.data(), 24, (uint64_t) first0);
    wr_u64(in.data(), 32, (uint64_t) first1);
    wr_u64(in.data(), 40, (uint64_t) first2);
    wr_u64(in.data(), 48, (uint64_t) first3);
    if (!mf30_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) l; (void) n_cards; (void) first0; (void) first1; (void) first2; (void) first3; return 0;
#endif
}

uint64_t blood_card_cut_split(int64_t n_cards) {
#ifdef _WIN32
    std::vector<uint8_t> in(16, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, (uint64_t) n_cards);
    if (!mf30_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) n_cards; return 0;
#endif
}

uint64_t blood_split_stage(int64_t cards_count, bool has_stq, bool kv_is_i8, bool mx8, bool dev0_ne_dev1) {
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, (uint64_t) cards_count);
    wr_u64(in.data(), 16, has_stq ? 1 : 0);
    wr_u64(in.data(), 24, kv_is_i8 ? 1 : 0);
    wr_u64(in.data(), 32, mx8 ? 1 : 0);
    wr_u64(in.data(), 40, dev0_ne_dev1 ? 1 : 0);
    if (!mf30_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) cards_count; (void) has_stq; (void) kv_is_i8; (void) mx8; (void) dev0_ne_dev1; return 0;
#endif
}

uint64_t blood_split_auto_cut(bool mode_is_split, bool cards_count_gt1, bool given_empty, bool diag_cut_le0) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, mode_is_split ? 1 : 0);
    wr_u64(in.data(), 16, cards_count_gt1 ? 1 : 0);
    wr_u64(in.data(), 24, given_empty ? 1 : 0);
    wr_u64(in.data(), 32, diag_cut_le0 ? 1 : 0);
    if (!mf30_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) mode_is_split; (void) cards_count_gt1; (void) given_empty; (void) diag_cut_le0; return 0;
#endif
}

SplitSpecFixedRoomCheck blood_split_spec_fixed_room(uint64_t i, uint64_t card_fixed, uint64_t main_fixed,
                                                    uint64_t reserve, uint64_t free, uint64_t k_split_margin) {
#ifdef _WIN32
    std::vector<uint8_t> in(56, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, i);
    wr_u64(in.data(), 16, card_fixed);
    wr_u64(in.data(), 24, main_fixed);
    wr_u64(in.data(), 32, reserve);
    wr_u64(in.data(), 40, free);
    wr_u64(in.data(), 48, k_split_margin);
    SplitSpecFixedRoomCheck r{0, 0};
    if (!mf30_run(in, out, err)) return r;
    r.fixed = rd_u64(out.data(), 0);
    r.room = rd_u64(out.data(), 8);
    return r;
#else
    (void) i; (void) card_fixed; (void) main_fixed; (void) reserve; (void) free; (void) k_split_margin; return {0, 0};
#endif
}

LaunchSplitRouteCheck blood_launch_split_route(uint64_t cards) {
#ifdef _WIN32
    std::vector<uint8_t> in(16, 0), out(24, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, cards);
    LaunchSplitRouteCheck r{0, 0, 0};
    if (!mf30_run(in, out, err)) return r;
    r.loop_launches = rd_u64(out.data(), 0);
    r.total_launches = rd_u64(out.data(), 8);
    r.wait_ring_size = rd_u64(out.data(), 16);
    return r;
#else
    (void) cards; return {0, 0, 0};
#endif
}

}  // namespace basalt::core::mf30
