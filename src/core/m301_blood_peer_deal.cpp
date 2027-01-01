// src/core/m301_blood_peer_deal.cpp - the M301 gpu-mode peer deal Blood ABI bridge. Loads
// blood_m193.dll once, packs the deal_peers flat input the pure Blood m301_peer_deal export expects
// (the peers' rooms and reserves, the peer_shares / shares_for reading, the measured links, the per-layer
// or per-expert units) and hands the deal back. The stock src/model/peer_hooks.cpp deal_peers consumes
// it under BLOOD_M301_PEER_DEAL=1; a missing DLL or a Blood error leaves ok = false so the consumer keeps
// the stock deal (precise fallback). Success-only count.
#include "basalt/core/m301_blood_peer_deal.hpp"

#include <atomic>
#include <array>
#include <bit>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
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
uint64_t fbits(double d) { uint64_t v; memcpy(&v, &d, 8); return v; }
uint64_t sx(int64_t v) { return (uint64_t) v; }

std::atomic<uint64_t> g_m301_calls{0};
#ifdef _WIN32
using M301Fn = uint64_t (*)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
struct Api {
    M301Fn run{};
    int32_t (*enter)(){};
    void (*leave)(){};
    int32_t (*trap)(){};
};
const Api& resolve() noexcept {
    static const Api api = []() noexcept -> Api {
        HMODULE h = LoadLibraryExW(L"blood_m193.dll", nullptr,
                                  LOAD_LIBRARY_SEARCH_APPLICATION_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!h) return {};
        Api a{std::bit_cast<M301Fn>(GetProcAddress(h, "m301_peer_deal")),
              std::bit_cast<int32_t(*)()>(GetProcAddress(h, "blood_thread_enter")),
              std::bit_cast<void(*)()>(GetProcAddress(h, "blood_thread_leave")),
              std::bit_cast<int32_t(*)()>(GetProcAddress(h, "blood_last_trap_code"))};
        if (!a.run || !a.enter || !a.leave || !a.trap) { FreeLibrary(h); return {}; }
        return a;
    }();
    return api;
}
bool m301_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out) {
    const auto& a = resolve();
    if (!a.run || a.enter() != 0) return false;
    struct Exit { const Api& a; ~Exit() { a.leave(); } } exit{a};
    std::array<uint8_t,512> err{};
    const uint8_t empty{}; uint8_t writable_empty{};
    try {
        const uint64_t rc = a.run(in.empty() ? &empty : in.data(), in.size(),
                                  out.empty() ? &writable_empty : out.data(), out.size(), err.data(), err.size());
        return a.trap() == 0 && rc == 0; // trap zero sentinel is not success
    } catch (...) { return false; }
}
#endif
}  // namespace

namespace basalt::core::m301 {

bool blood_peer_deal_enabled() {
    const char* e = std::getenv("BLOOD_M301_PEER_DEAL");
    return e != nullptr && std::string(e) == "1";
}
uint64_t call_count() { return g_m301_calls.load(std::memory_order_relaxed); }
bool m301_run_raw(std::vector<uint8_t>& in, std::vector<uint8_t>& out) {
#ifdef _WIN32
    return m301_run(in, out);
#else
    (void) in; (void) out; return false;
#endif
}

PeerDealM blood_deal_peers(size_t n, int deal, const std::vector<uint64_t>& unit, uint64_t block_most,
                           bool main_holds_all, bool given, int stage_layers, int stage_lo, int n_layers,
                           const std::vector<uint64_t>& room, const std::vector<uint64_t>& reserves,
                           const std::vector<double>& shares, const std::vector<double>& stage_shares,
                           const std::vector<double>& link_gbps) {
#ifdef _WIN32
    PeerDealM r;
    const size_t peers = n >= 2 ? n - 1 : 0;
    const size_t un = unit.size();
    if (n < 2 || n > 16 || deal < 0 || deal > 2 || block_most > INT_MAX ||
        stage_layers < 0 || n_layers < 0 || un > INT_MAX ||
        (deal == 1 && un >= 2048 / n) || un > (SIZE_MAX - 1024) / 8) return r;
    for (double v : shares) if (!std::isfinite(v) || v < 0) return r;
    for (double v : stage_shares) if (!std::isfinite(v) || v < 0) return r;
    for (double v : link_gbps) if (!std::isfinite(v)) return r;
    // in: mode n peers deal unit_n block_most main_holds_all given stage_layers stage_lo n_layers
    //     rooms_at reserves_at shares_at stage_shares_at link_gbps_at unit_at.
    const size_t rooms_at = 136, reserves_at = rooms_at + n * 8, shares_at = reserves_at + peers * 8,
                 stage_shares_at = shares_at + n * 8, link_gbps_at = stage_shares_at + n * 8,
                 unit_at = link_gbps_at + n * 8;
    std::vector<uint8_t> in(unit_at + un * 8, 0);
    wr_u64(in.data(), 0, 0); wr_u64(in.data(), 8, sx((int64_t) n)); wr_u64(in.data(), 16, sx((int64_t) peers));
    wr_u64(in.data(), 24, sx(deal)); wr_u64(in.data(), 32, sx((int64_t) un));
    wr_u64(in.data(), 40, sx((int64_t) block_most)); wr_u64(in.data(), 48, main_holds_all ? 1 : 0);
    wr_u64(in.data(), 56, given ? 1 : 0); wr_u64(in.data(), 64, sx(stage_layers));
    wr_u64(in.data(), 72, sx(stage_lo)); wr_u64(in.data(), 80, sx(n_layers));
    wr_u64(in.data(), 88, sx(rooms_at)); wr_u64(in.data(), 96, sx(reserves_at));
    wr_u64(in.data(), 104, sx(shares_at)); wr_u64(in.data(), 112, sx(stage_shares_at));
    wr_u64(in.data(), 120, sx(link_gbps_at)); wr_u64(in.data(), 128, sx(unit_at));
    for (size_t i = 0; i < n; ++i) wr_u64(in.data(), rooms_at + i * 8, sx((int64_t) (i < room.size() ? room[i] : 0)));
    for (size_t i = 0; i < peers; ++i) wr_u64(in.data(), reserves_at + i * 8, sx((int64_t) (i < reserves.size() ? reserves[i] : 0)));
    for (size_t i = 0; i < n; ++i) {
        wr_u64(in.data(), shares_at + i * 8, fbits(i < shares.size() ? shares[i] : 0.0));
        wr_u64(in.data(), stage_shares_at + i * 8, fbits(i < stage_shares.size() ? stage_shares[i] : 0.0));
        wr_u64(in.data(), link_gbps_at + i * 8, fbits(link_gbps.size() == n ? link_gbps[i] : 0.0));
    }
    for (size_t i = 0; i < un; ++i) wr_u64(in.data(), unit_at + i * 8, sx((int64_t) unit[i]));
    // out: error refuse_card refuse_why homes first[n] end[n] owner[un] held[n] bytes[n] stage_first[n].
    const size_t first_at = 32, end_at = first_at + n * 8, owner_at = end_at + n * 8,
                 held_at = owner_at + un * 8, bytes_at = held_at + n * 8, stage_first_at = bytes_at + n * 8;
    std::vector<uint8_t> out(stage_first_at + n * 8, 0);
    if (!m301_run(in, out)) return r;
    if (rd_u64(out.data(),0)>1 || rd_u64(out.data(),16)>1 || rd_u64(out.data(),24)>block_most ||
        (rd_u64(out.data(),0)!=0 && (rd_u64(out.data(),8)==0 || rd_u64(out.data(),8)>=n))) return r;
    r.error = rd_u64(out.data(), 0) != 0;
    r.refuse_card = (size_t) rd_u64(out.data(), 8);
    r.main_holds_all = rd_u64(out.data(), 16) != 0;
    r.homes = (int) rd_u64(out.data(), 24);
    // stock deal_peers sets stage_first only when there are prompt stages (stage_layers > 0) and the deal
    // did not refuse (a refusal returns before the stages are cut).
    if (stage_layers > 0 && !r.error) {
        r.stage_first.assign(n, 0);
        for (size_t i = 0; i < n; ++i) {
            auto v=rd_u64(out.data(),stage_first_at+i*8); if(v>INT_MAX) return {};
            r.stage_first[i]=(int)v;
        }
    }
    // stock deal_peers: Blocks sets homes / first / end (owner / held / bytes stay empty); Experts sets
    // owner / held / bytes (first / end stay empty, homes 0). Mirror that so the placement matches stock.
    if (deal == 1) {   // Blocks.
        r.first.assign(n, 0);
        r.end.assign(n, 0);
        for (size_t i = 0; i < n; ++i) {
            const auto lo=rd_u64(out.data(),first_at+i*8), hi=rd_u64(out.data(),end_at+i*8);
            if(lo>hi || hi>un) return {};
            r.first[i]=(int)lo; r.end[i]=(int)hi;
        }
    } else if (deal == 2) {   // Experts.
        r.owner.assign(un, -1);
        r.held.assign(n, 0);
        r.bytes.assign(n, 0);
        for (size_t i = 0; i < n; ++i) {
            r.held[i] = (int64_t) rd_u64(out.data(), held_at + i * 8);
            r.bytes[i] = rd_u64(out.data(), bytes_at + i * 8);
        }
        for (size_t i=0;i<un;++i) {
            auto v=rd_u64(out.data(),owner_at+i*8);
            if(v!=UINT64_MAX && (v==0 || v>=n)) return {};
            r.owner[i]=v==UINT64_MAX ? -1 : (int)v;
        }
        for(auto h:r.held) if(h<0 || (uint64_t)h>un) return {};
    }
    r.ok=true;
    g_m301_calls.fetch_add(1,std::memory_order_relaxed);
    return r;
#else
    (void) n; (void) deal; (void) unit; (void) block_most; (void) main_holds_all; (void) given;
    (void) stage_layers; (void) stage_lo; (void) n_layers; (void) room; (void) reserves; (void) shares;
    (void) stage_shares; (void) link_gbps;
    return {};
#endif
}

}  // namespace basalt::core::m301