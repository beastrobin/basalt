// src/core/m298_blood_tier_plan.cpp - the M298 expert tier placement orchestration Blood ABI bridge.
// Loads blood_m193.dll once, packs each mode's flat input the pure Blood m298_tier_plan export expects
// and hands the plan back. The stock src/model/memory_plan.cpp plan_tier / plan_tier_card consume it
// under BLOOD_M298_TIER_PLAN=1; a missing DLL or a Blood error leaves ok = false so the consumer keeps
// the stock plan (safe fallback). Success-only count.
#include "basalt/core/m298_blood_tier_plan.hpp"

#include <atomic>
#include <array>
#include <bit>
#include <climits>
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
uint64_t sx(int64_t v) { return (uint64_t) v; }

std::atomic<uint64_t> g_m298_calls{0};
#ifdef _WIN32
using M298Fn = uint64_t (*)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
struct Api {
    M298Fn run{};
    int32_t (*enter)(){};
    void (*leave)(){};
    int32_t (*trap)(){};
};
const Api& resolve() noexcept {
    static const Api api = []() noexcept -> Api {
        HMODULE h = LoadLibraryExW(L"blood_m193.dll", nullptr,
                                  LOAD_LIBRARY_SEARCH_APPLICATION_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!h) return {};
        Api a{std::bit_cast<M298Fn>(GetProcAddress(h, "m298_tier_plan")),
              std::bit_cast<int32_t(*)()>(GetProcAddress(h, "blood_thread_enter")),
              std::bit_cast<void(*)()>(GetProcAddress(h, "blood_thread_leave")),
              std::bit_cast<int32_t(*)()>(GetProcAddress(h, "blood_last_trap_code"))};
        if (!a.run || !a.enter || !a.leave || !a.trap) { FreeLibrary(h); return {}; }
        return a;
    }();
    return api;
}
bool m298_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out) {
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

namespace basalt::core::m298 {

bool blood_tier_plan_enabled() {
    const char* e = std::getenv("BLOOD_M298_TIER_PLAN");
    return e != nullptr && std::string(e) == "1";
}
uint64_t call_count() { return g_m298_calls.load(std::memory_order_relaxed); }
bool m298_run_raw(std::vector<uint8_t>& in, std::vector<uint8_t>& out) {
#ifdef _WIN32
    return m298_run(in, out);
#else
    (void) in; (void) out; return false;
#endif
}

TierPlanM blood_plan_tier(const model::TierAsk& a, uint64_t usable, uint64_t usable_phys, uint64_t whole,
                          uint64_t plan_extra) {
#ifdef _WIN32
    TierPlanM r;
    const size_t nb = a.blob.size();
    if(a.n_expert<0 || a.top_k<0 || a.peer_slots<0 || nb>(SIZE_MAX-192)/8) return r;
    std::vector<uint8_t> in(192 + nb * 8, 0), out(72, 0);
    wr_u64(in.data(), 0, 0); wr_u64(in.data(), 8, sx((int64_t) nb)); wr_u64(in.data(), 16, sx(a.n_expert));
    wr_u64(in.data(), 24, sx(a.top_k)); wr_u64(in.data(), 32, sx((int64_t) a.free));
    wr_u64(in.data(), 40, sx((int64_t) a.copies)); wr_u64(in.data(), 48, sx((int64_t) a.homes));
    wr_u64(in.data(), 56, sx((int64_t) a.beside_homes)); wr_u64(in.data(), 64, sx((int64_t) a.modules));
    wr_u64(in.data(), 72, sx((int64_t) a.caches)); wr_u64(in.data(), 80, sx((int64_t) a.per_off));
    wr_u64(in.data(), 88, sx((int64_t) a.vram_floor)); wr_u64(in.data(), 96, sx((int64_t) a.kv_floor));
    wr_u64(in.data(), 104, sx((int64_t) a.kv_floor_one_conv)); wr_u64(in.data(), 112, sx(a.peer_slots));
    wr_u64(in.data(), 120, sx(a.cap)); wr_u64(in.data(), 128, sx(a.diag_tier_ram));
    wr_u64(in.data(), 136, sx((int64_t) a.resident_budget)); wr_u64(in.data(), 144, sx((int64_t) a.host_buffers));
    wr_u64(in.data(), 152, sx((int64_t) a.ram_reserve)); wr_u64(in.data(), 160, sx((int64_t) plan_extra));
    wr_u64(in.data(), 168, sx((int64_t) usable)); wr_u64(in.data(), 176, sx((int64_t) usable_phys));
    wr_u64(in.data(), 184, sx((int64_t) whole));
    for (size_t i = 0; i < nb; ++i) wr_u64(in.data(), 192 + i * 8, sx((int64_t) a.blob[i]));
    if (!m298_run(in, out)) return r;
    for (size_t i=0;i<7;++i) if(rd_u64(out.data(),i*8)>(uint64_t)a.n_expert) return r;
    r.room = (int) rd_u64(out.data(), 0);
    r.main = (int) rd_u64(out.data(), 8);
    r.peer = (int) rd_u64(out.data(), 16);
    r.ram = (int) rd_u64(out.data(), 24);
    r.file = (int) rd_u64(out.data(), 32);
    r.base = (int64_t) rd_u64(out.data(), 40);
    r.start = (int64_t) rd_u64(out.data(), 48);
    r.one_each = rd_u64(out.data(), 56);
    r.one_each_ram = rd_u64(out.data(), 64);
    if(r.one_each!=0 && (int64_t)r.main+r.peer+r.ram+r.file!=a.n_expert) return {};
    r.ok=true;g_m298_calls.fetch_add(1,std::memory_order_relaxed);
    return r;
#else
    (void) a; (void) usable; (void) usable_phys; (void) whole; (void) plan_extra; return {};
#endif
}

TierCardM blood_plan_tier_card(const model::CardMemory& c, int n_expert, int n_layers, int top_k,
                               uint64_t caches, const model::TierFit& f, bool why_empty) {
#ifdef _WIN32
    TierCardM r;
    if(n_expert<0 || n_layers<0 || top_k<0 || f.main<0 || f.peer<0 || f.ram<0 || f.file<0 || f.base<0 || f.start<0) return r;
    std::vector<uint8_t> in(128, 0), out(56, 0);
    wr_u64(in.data(), 0, 1); wr_u64(in.data(), 8, sx((int64_t) c.kv)); wr_u64(in.data(), 16, sx((int64_t) c.kv_full));
    wr_u64(in.data(), 24, sx((int64_t) caches)); wr_u64(in.data(), 32, sx(n_expert));
    wr_u64(in.data(), 40, sx(n_layers)); wr_u64(in.data(), 48, sx(top_k));
    wr_u64(in.data(), 56, sx((int64_t) f.one_each)); wr_u64(in.data(), 64, sx((int64_t) f.one_each_ram));
    wr_u64(in.data(), 72, sx(f.main)); wr_u64(in.data(), 80, sx(f.peer));
    wr_u64(in.data(), 88, sx(f.ram)); wr_u64(in.data(), 96, sx(f.file));
    wr_u64(in.data(), 104, sx(f.base)); wr_u64(in.data(), 112, sx(f.start));
    wr_u64(in.data(), 120, why_empty ? 1 : 0);
    if (!m298_run(in, out)) return r;
    if(rd_u64(out.data(),40)>1 || rd_u64(out.data(),48)>1 ||
       rd_u64(out.data(),0)>INT64_MAX || rd_u64(out.data(),16)>INT64_MAX || rd_u64(out.data(),24)>INT64_MAX) return r;
    r.experts = (int64_t) rd_u64(out.data(), 0);
    r.expert_bytes = rd_u64(out.data(), 8);
    r.experts_full = (int64_t) rd_u64(out.data(), 16);
    r.host_experts_add = (int64_t) rd_u64(out.data(), 24);
    r.host_expert_bytes_add = rd_u64(out.data(), 32);
    r.fit_empty = rd_u64(out.data(), 40) != 0;
    r.refuse_card = rd_u64(out.data(), 48) != 0;
    r.ok=true;g_m298_calls.fetch_add(1,std::memory_order_relaxed);
    return r;
#else
    (void) c; (void) n_expert; (void) n_layers; (void) top_k; (void) caches; (void) f; (void) why_empty; return {};
#endif
}

}  // namespace basalt::core::m298