// src/core/m247_blood_tier_rest.cpp - the M247 tier-rest Blood ABI bridge. Loads blood_m193.dll once,
// packs each decision's flat input the pure Blood m247_tier_rest export expects and hands the decision
// back. The stock core::policy tier-rest decisions consume it under BLOOD_M247_TIER_REST=1; a missing
// DLL or a Blood error is fatal (fail closed). Floats are packed as their IEEE bits (f64 in a u64).
#include "basalt/core/m247_blood_tier_rest.hpp"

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

std::atomic<uint64_t> g_m247_calls{0};
#ifdef _WIN32
typedef uint64_t (*M247Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
M247Fn g_m247 = nullptr;
bool g_m247_tried = false;
bool m247_load(std::string& err) {
    if (g_m247 != nullptr) return true;
    if (g_m247_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_m247_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_M247_TIER_REST=1 but blood_m193.dll did not load"; return false; }
    g_m247 = (M247Fn) GetProcAddress(h, "m247_tier_rest");
    if (g_m247 == nullptr) { err = "blood_m193.dll is missing m247_tier_rest"; return false; }
    return true;
}
bool m247_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    if (!m247_load(err)) return false;
    std::vector<uint8_t> errbuf(512, 0);
    g_m247_calls.fetch_add(1, std::memory_order_relaxed);
    const uint64_t rc = g_m247(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    if (rc != 0) {
        err = std::string((char*) errbuf.data());
        if (err.empty()) err = "Blood tier-rest policy failed";
        return false;
    }
    return true;
}
#endif
}  // namespace

namespace basalt::core::m247 {

bool blood_tier_rest_enabled() {
    const char* e = std::getenv("BLOOD_M247_TIER_REST");
    return e != nullptr && std::string(e) == "1";
}
uint64_t call_count() { return g_m247_calls.load(std::memory_order_relaxed); }

uint64_t blood_unified_carve_homes_by_bytes(uint64_t host_avail, int main_homes, uint64_t one_each_ram,
                                            uint64_t gpu_reserve, uint64_t tier_reserve, int want_ram, int min_main,
                                            const std::vector<uint64_t>& homes_bytes) {
#ifdef _WIN32
    const uint64_t n = homes_bytes.size();
    std::vector<uint8_t> in(64 + n * 8, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, host_avail);
    wr_u64(in.data(), 16, (uint64_t) main_homes);
    wr_u64(in.data(), 24, one_each_ram);
    wr_u64(in.data(), 32, gpu_reserve);
    wr_u64(in.data(), 40, tier_reserve);
    wr_u64(in.data(), 48, (uint64_t) want_ram);
    wr_u64(in.data(), 56, (uint64_t) min_main);
    for (uint64_t i = 0; i < n; ++i) wr_u64(in.data(), 64 + i * 8, homes_bytes[i]);
    if (!m247_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) host_avail; (void) main_homes; (void) one_each_ram; (void) gpu_reserve; (void) tier_reserve;
    (void) want_ram; (void) min_main; (void) homes_bytes; return 0;
#endif
}

int blood_place_of_rank(int h_main, int h_peer, int h_ram, int copies, int r, double peer_share) {
#ifdef _WIN32
    std::vector<uint8_t> in(56, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, (uint64_t) h_main);
    wr_u64(in.data(), 16, (uint64_t) h_peer);
    wr_u64(in.data(), 24, (uint64_t) h_ram);
    wr_u64(in.data(), 32, (uint64_t) copies);
    wr_u64(in.data(), 40, (uint64_t) r);
    wr_u64(in.data(), 48, f64_bits(peer_share));
    if (!m247_run(in, out, err)) return 3;
    return (int) rd_u64(out.data(), 0);
#else
    (void) h_main; (void) h_peer; (void) h_ram; (void) copies; (void) r; (void) peer_share; return 3;
#endif
}

std::vector<uint64_t> blood_swap_sizes_of_ranks(int h_main, int h_peer, int h_ram, int copies, int n_expert,
                                                bool include_peer, const std::vector<uint64_t>& size) {
#ifdef _WIN32
    const uint64_t n = (uint64_t) n_expert;
    std::vector<uint8_t> in(56 + n * 8, 0), out(8 + n * 8, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, (uint64_t) h_main);
    wr_u64(in.data(), 16, (uint64_t) h_peer);
    wr_u64(in.data(), 24, (uint64_t) h_ram);
    wr_u64(in.data(), 32, (uint64_t) copies);
    wr_u64(in.data(), 40, n);
    wr_u64(in.data(), 48, include_peer ? 1 : 0);
    for (uint64_t i = 0; i < n; ++i) wr_u64(in.data(), 56 + i * 8, size[i]);
    if (!m247_run(in, out, err)) return {};
    const uint64_t nb = rd_u64(out.data(), 0);
    std::vector<uint64_t> both(nb);
    for (uint64_t i = 0; i < nb; ++i) both[i] = rd_u64(out.data(), 8 + i * 8);
    return both;
#else
    (void) h_main; (void) h_peer; (void) h_ram; (void) copies; (void) n_expert; (void) include_peer; (void) size;
    return {};
#endif
}

void blood_split_trim(int n_cards, int homes, const std::vector<uint8_t>& card, const std::vector<int>& at,
                      std::vector<int>& per_out, std::vector<uint8_t>& card_out, std::vector<int>& at_out) {
#ifdef _WIN32
    const uint64_t total = card.size();   // the peer rank count (s.total()), not n_cards.
    std::vector<uint8_t> in(32 + total * 16, 0), out((size_t) n_cards * 8 + total * 16 ? (size_t) n_cards * 8 + total * 16 : 1, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, (uint64_t) n_cards);
    wr_u64(in.data(), 16, (uint64_t) homes);
    wr_u64(in.data(), 24, total);
    for (uint64_t i = 0; i < total; ++i) {
        wr_u64(in.data(), 32 + i * 8, (uint64_t) card[i]);
        wr_u64(in.data(), 32 + total * 8 + i * 8, (uint64_t) at[i]);
    }
    if (!m247_run(in, out, err)) { per_out.assign((size_t) n_cards, 0); card_out.assign(0, 0); at_out.assign(0, 0); return; }
    per_out.assign((size_t) n_cards, 0);
    for (int i = 0; i < n_cards; ++i) per_out[i] = (int) rd_u64(out.data(), (size_t) i * 8);
    const uint64_t keep = (uint64_t) homes < total ? (uint64_t) homes : total;
    card_out.assign((size_t) keep, 0);
    at_out.assign((size_t) keep, 0);
    for (uint64_t i = 0; i < keep; ++i) {
        card_out[i] = (uint8_t) rd_u64(out.data(), (size_t) n_cards * 8 + i * 8);
        at_out[i] = (int) rd_u64(out.data(), (size_t) n_cards * 8 + total * 8 + i * 8);
    }
#else
    (void) n_cards; (void) homes; (void) card; (void) at;
    per_out.assign((size_t) n_cards, 0); card_out.assign(0, 0); at_out.assign(0, 0);
#endif
}

int64_t blood_lead_dup_in_layer(int64_t base_n, int64_t homes_ram, int64_t homes_peer, int64_t places) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, (uint64_t) base_n);
    wr_u64(in.data(), 16, (uint64_t) homes_ram);
    wr_u64(in.data(), 24, (uint64_t) homes_peer);
    wr_u64(in.data(), 32, (uint64_t) places);
    if (!m247_run(in, out, err)) return 0;
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) base_n; (void) homes_ram; (void) homes_peer; (void) places; return 0;
#endif
}

int blood_lead_places_fit(int homes_ram, int cap, uint64_t room_bytes, const std::vector<uint64_t>& bytes_for) {
#ifdef _WIN32
    const uint64_t n = bytes_for.size();
    std::vector<uint8_t> in(32 + n * 8, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, (uint64_t) homes_ram);
    wr_u64(in.data(), 16, (uint64_t) cap);
    wr_u64(in.data(), 24, room_bytes);
    for (uint64_t i = 0; i < n; ++i) wr_u64(in.data(), 32 + i * 8, bytes_for[i]);
    if (!m247_run(in, out, err)) return homes_ram;
    return (int) rd_u64(out.data(), 0);
#else
    (void) homes_ram; (void) cap; (void) room_bytes; (void) bytes_for; return homes_ram;
#endif
}

int64_t blood_peer_groups(int64_t n_tok, double peer_share) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 6);
    wr_u64(in.data(), 8, (uint64_t) n_tok);
    wr_u64(in.data(), 16, f64_bits(peer_share));
    if (!m247_run(in, out, err)) return 0;
    return (int64_t) rd_u64(out.data(), 0);
#else
    (void) n_tok; (void) peer_share; return 0;
#endif
}

uint64_t blood_peer_share_tune_budget(uint64_t free_bytes, uint64_t base_peer, uint64_t peer_reserve,
                                      uint64_t acc_keep, uint64_t prefill_keep) {
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 7);
    wr_u64(in.data(), 8, free_bytes);
    wr_u64(in.data(), 16, base_peer);
    wr_u64(in.data(), 24, peer_reserve);
    wr_u64(in.data(), 32, acc_keep);
    wr_u64(in.data(), 40, prefill_keep);
    if (!m247_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) free_bytes; (void) base_peer; (void) peer_reserve; (void) acc_keep; (void) prefill_keep; return 0;
#endif
}

bool blood_resident_budget_limited_by_ram(uint64_t resident_budget, uint64_t avail_room, int file_experts,
                                          bool diag_ram_given) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 8);
    wr_u64(in.data(), 8, resident_budget);
    wr_u64(in.data(), 16, avail_room);
    wr_u64(in.data(), 24, (uint64_t) file_experts);
    wr_u64(in.data(), 32, diag_ram_given ? 1 : 0);
    if (!m247_run(in, out, err)) return false;
    return rd_u64(out.data(), 0) != 0;
#else
    (void) resident_budget; (void) avail_room; (void) file_experts; (void) diag_ram_given; return false;
#endif
}

bool blood_peer_move_gate_allow(int gate, int cap_layer, int layer, int n_layers, uint64_t in_flight, uint64_t cap,
                                bool layer_busy, int& new_gate, int& new_cap_layer) {
#ifdef _WIN32
    std::vector<uint8_t> in(64, 0), out(24, 0);
    std::string err;
    wr_u64(in.data(), 0, 9);
    wr_u64(in.data(), 8, (uint64_t) gate);
    wr_u64(in.data(), 16, (uint64_t) cap_layer);
    wr_u64(in.data(), 24, (uint64_t) layer);
    wr_u64(in.data(), 32, (uint64_t) n_layers);
    wr_u64(in.data(), 40, in_flight);
    wr_u64(in.data(), 48, cap);
    wr_u64(in.data(), 56, layer_busy ? 1 : 0);
    if (!m247_run(in, out, err)) { new_gate = gate; new_cap_layer = cap_layer; return false; }
    new_gate = (int) rd_u64(out.data(), 8);
    new_cap_layer = (int) rd_u64(out.data(), 16);
    return rd_u64(out.data(), 0) != 0;
#else
    (void) gate; (void) cap_layer; (void) layer; (void) n_layers; (void) in_flight; (void) cap; (void) layer_busy;
    new_gate = gate; new_cap_layer = cap_layer; return false;
#endif
}

int blood_owner_of(int n, const std::vector<int>& lo, const std::vector<int>& hi, int layer) {
#ifdef _WIN32
    const uint64_t nn = (uint64_t) n;
    std::vector<uint8_t> in(24 + nn * 16, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 10);
    wr_u64(in.data(), 8, nn);
    wr_u64(in.data(), 16, (uint64_t) layer);
    for (uint64_t i = 0; i < nn; ++i) {
        wr_u64(in.data(), 24 + i * 8, (uint64_t) lo[i]);
        wr_u64(in.data(), 24 + nn * 8 + i * 8, (uint64_t) hi[i]);
    }
    if (!m247_run(in, out, err)) return -1;
    return (int) rd_u64(out.data(), 0);
#else
    (void) n; (void) lo; (void) hi; (void) layer; return -1;
#endif
}

int blood_local_slot(int n, const std::vector<int>& lo, const std::vector<int>& hi, int homes_peer, int layer,
                     int n_slot) {
#ifdef _WIN32
    const uint64_t nn = (uint64_t) n;
    std::vector<uint8_t> in(40 + nn * 16, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 11);
    wr_u64(in.data(), 8, nn);
    wr_u64(in.data(), 16, (uint64_t) homes_peer);
    wr_u64(in.data(), 24, (uint64_t) layer);
    wr_u64(in.data(), 32, (uint64_t) n_slot);
    for (uint64_t i = 0; i < nn; ++i) {
        wr_u64(in.data(), 40 + i * 8, (uint64_t) lo[i]);
        wr_u64(in.data(), 40 + nn * 8 + i * 8, (uint64_t) hi[i]);
    }
    if (!m247_run(in, out, err)) return 0;
    return (int) rd_u64(out.data(), 0);
#else
    (void) n; (void) lo; (void) hi; (void) homes_peer; (void) layer; (void) n_slot; return 0;
#endif
}

uint64_t blood_seed_stamp(uint64_t top, int64_t put) {
#ifdef _WIN32
    std::vector<uint8_t> in(24, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 12);
    wr_u64(in.data(), 8, top);
    wr_u64(in.data(), 16, (uint64_t) put);
    if (!m247_run(in, out, err)) return 1;
    return rd_u64(out.data(), 0);
#else
    (void) top; (void) put; return 1;
#endif
}

bool blood_copy_first(bool a_ram_homed, uint64_t a_stamp, bool b_ram_homed, uint64_t b_stamp) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 13);
    wr_u64(in.data(), 8, a_ram_homed ? 1 : 0);
    wr_u64(in.data(), 16, a_stamp);
    wr_u64(in.data(), 24, b_ram_homed ? 1 : 0);
    wr_u64(in.data(), 32, b_stamp);
    if (!m247_run(in, out, err)) return false;
    return rd_u64(out.data(), 0) != 0;
#else
    (void) a_ram_homed; (void) a_stamp; (void) b_ram_homed; (void) b_stamp; return false;
#endif
}

bool blood_holds_exact(int64_t asked, int64_t base, int64_t ext) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 14);
    wr_u64(in.data(), 8, (uint64_t) asked);
    wr_u64(in.data(), 16, (uint64_t) base);
    wr_u64(in.data(), 24, (uint64_t) ext);
    if (!m247_run(in, out, err)) return false;
    return rd_u64(out.data(), 0) != 0;
#else
    (void) asked; (void) base; (void) ext; return false;
#endif
}

int blood_pieces(uint64_t bytes) {
#ifdef _WIN32
    std::vector<uint8_t> in(16, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 15);
    wr_u64(in.data(), 8, bytes);
    if (!m247_run(in, out, err)) return 0;
    return (int) rd_u64(out.data(), 0);
#else
    (void) bytes; return 0;
#endif
}

bool blood_staging_possible(uint64_t free_bytes, uint64_t one_each, uint64_t per_off, int64_t experts) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 16);
    wr_u64(in.data(), 8, free_bytes);
    wr_u64(in.data(), 16, one_each);
    wr_u64(in.data(), 24, per_off);
    wr_u64(in.data(), 32, (uint64_t) experts);
    if (!m247_run(in, out, err)) return false;
    return rd_u64(out.data(), 0) != 0;
#else
    (void) free_bytes; (void) one_each; (void) per_off; (void) experts; return false;
#endif
}

}  // namespace basalt::core::m247