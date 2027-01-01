// src/core/m296_blood_dflash2_commit.cpp - the M296 DFlash2 block drafter's commit host planning Blood
// ABI bridge. Loads blood_m193.dll once, packs each mode's flat input the pure Blood m296_dflash2_commit
// export expects and hands the plan back. The stock decode/dflash2_commit.cpp consumes it under
// BLOOD_M296_DFLASH2_COMMIT=1; a missing DLL or a Blood error leaves ok = false so the consumer keeps the
// stock decision (safe fallback). Success-only count.
#include "basalt/core/m296_blood_dflash2_commit.hpp"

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
// a signed value as the flat u64 ABI carries it (two's complement).
uint64_t sx(int64_t v) { return (uint64_t) v; }

std::atomic<uint64_t> g_m296_calls{0};
#ifdef _WIN32
using M296Fn=uint64_t(*)(const uint8_t*,size_t,uint8_t*,size_t,uint8_t*,size_t);
struct Api {
    M296Fn run{};int32_t(*enter)(){};void(*leave)(){};int32_t(*trap)(){};
};
const Api& resolve() noexcept {
    static const Api api=[]() noexcept -> Api {
        HMODULE h=LoadLibraryExW(L"blood_m193.dll",nullptr,LOAD_LIBRARY_SEARCH_APPLICATION_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);
        if(!h)return {};
        Api a{std::bit_cast<M296Fn>(GetProcAddress(h,"m296_dflash2_commit")),
              std::bit_cast<int32_t(*)()>(GetProcAddress(h,"blood_thread_enter")),
              std::bit_cast<void(*)()>(GetProcAddress(h,"blood_thread_leave")),
              std::bit_cast<int32_t(*)()>(GetProcAddress(h,"blood_last_trap_code"))};
        if(!a.run||!a.enter||!a.leave||!a.trap){FreeLibrary(h);return {};}
        return a;
    }();
    return api;
}
bool m296_run(std::vector<uint8_t>& in,std::vector<uint8_t>& out) {
    const auto&a=resolve();if(!a.run||a.enter()!=0)return false;
    struct Exit{const Api&a;~Exit(){a.leave();}} exit{a};
    std::array<uint8_t,512> err{};const uint8_t empty{};uint8_t writable_empty{};
    try{
        const auto rc=a.run(in.empty()?&empty:in.data(),in.size(),out.empty()?&writable_empty:out.data(),out.size(),err.data(),err.size());
        return a.trap()==0&&rc==0;
    }catch(...){return false;}
}
#endif
}  // namespace

namespace basalt::core::m296 {

bool blood_dflash2_commit_enabled() {
    const char* e = std::getenv("BLOOD_M296_DFLASH2_COMMIT");
    return e != nullptr && std::string(e) == "1";
}
uint64_t call_count() { return g_m296_calls.load(std::memory_order_relaxed); }
bool m296_run_raw(std::vector<uint8_t>& in,std::vector<uint8_t>& out){
#ifdef _WIN32
    return m296_run(in,out);
#else
    (void)in;(void)out;return false;
#endif
}

CommitPlanM blood_commit_plan(int lane, int sess, int row0, int n, int64_t pos, int lane_rows, bool has_rings,
                              int scratch_rows, int lanes_count, int64_t at, int kstages, int64_t from_cur,
                              int64_t srows) {
#ifdef _WIN32
    CommitPlanM r;
    std::vector<uint8_t> in(112, 0), out(56, 0);
    wr_u64(in.data(), 0, 0); wr_u64(in.data(), 8, sx(lane)); wr_u64(in.data(), 16, sx(sess));
    wr_u64(in.data(), 24, sx(row0)); wr_u64(in.data(), 32, sx(n)); wr_u64(in.data(), 40, sx(pos));
    wr_u64(in.data(), 48, sx(lane_rows)); wr_u64(in.data(), 56, has_rings ? 1 : 0);
    wr_u64(in.data(), 64, sx(scratch_rows)); wr_u64(in.data(), 72, sx(lanes_count));
    wr_u64(in.data(), 80, sx(at)); wr_u64(in.data(), 88, sx(kstages)); wr_u64(in.data(), 96, sx(from_cur));
    wr_u64(in.data(), 104, sx(srows));
    if (!m296_run(in, out)) return r;
    if(rd_u64(out.data(),0)!=1||rd_u64(out.data(),8)>2||rd_u64(out.data(),16)>1)return r;
    r.error=rd_u64(out.data(),8);
    r.split = rd_u64(out.data(), 16);
    r.step = rd_u64(out.data(), 24);
    r.n_sub = rd_u64(out.data(), 32);
    r.ring_at_next = rd_u64(out.data(), 40);
    r.from_next=rd_u64(out.data(),48);
    if(n>0&&r.error==0){
        if(r.split){if(r.step==0||r.step>=(uint64_t)n)return {}; }
        else if(r.ring_at_next<(uint64_t)n||r.ring_at_next>INT64_MAX||kstages<=0||srows<=0||srows>INT64_MAX/kstages||r.ring_at_next>(uint64_t)(kstages*srows))return {};
    }
    r.ok=true;g_m296_calls.fetch_add(1,std::memory_order_relaxed);
    return r;
#else
    (void) lane; (void) sess; (void) row0; (void) n; (void) pos; (void) lane_rows; (void) has_rings;
    (void) scratch_rows; (void) lanes_count; (void) at; (void) kstages; (void) from_cur; (void) srows;
    return {};
#endif
}

KvLayersM blood_kv_layers(int64_t layers, int64_t ktap_rows, int64_t kv_rows, int64_t T) {
#ifdef _WIN32
    KvLayersM r;
    std::vector<uint8_t> in(40, 0), out(24, 0);
    wr_u64(in.data(), 0, 1); wr_u64(in.data(), 8, sx(layers)); wr_u64(in.data(), 16, sx(ktap_rows));
    wr_u64(in.data(), 24, sx(kv_rows)); wr_u64(in.data(), 32, sx(T));
    if (!m296_run(in, out)) return r;
    r.per = rd_u64(out.data(), 0);
    r.n_chunks = rd_u64(out.data(), 8);
    r.has_layers=rd_u64(out.data(),16);
    if(r.per==0||r.per>INT_MAX||r.has_layers>1)return {};
    r.ok=true;g_m296_calls.fetch_add(1,std::memory_order_relaxed);
    return r;
#else
    (void) layers; (void) ktap_rows; (void) kv_rows; (void) T; return {};
#endif
}

CommitWindowM blood_commit_window(int count, int rings_count, int ksegs_max, int lane_rows_0, int row0_0,
                                  const int* row0, const int* n) {
#ifdef _WIN32
    CommitWindowM r;
    if(count>64||(count>0&&(!row0||!n)))return r;
    // in: [0]mode [8]count [16]rings_count [24]ksegs_max [32]lane_rows_0 [40]row0_0 [56..]row0[] [568..]n[].
    std::vector<uint8_t> in(56 + 64 * 8 * 2, 0), out(24, 0);
    wr_u64(in.data(), 0, 2); wr_u64(in.data(), 8, sx(count)); wr_u64(in.data(), 16, sx(rings_count));
    wr_u64(in.data(), 24, sx(ksegs_max)); wr_u64(in.data(), 32, sx(lane_rows_0)); wr_u64(in.data(), 40, sx(row0_0));
    const int ccount = count < 64 ? count : 64;
    for (int i = 0; i < ccount; ++i) {
        wr_u64(in.data(), 56 + (size_t) i * 8, sx(row0[i]));
        wr_u64(in.data(), 568 + (size_t) i * 8, sx(n[i]));
    }
    if (!m296_run(in, out)) return r;
    if(rd_u64(out.data(),0)!=1||rd_u64(out.data(),8)>3)return r;
    r.error = rd_u64(out.data(), 8);
    r.T=rd_u64(out.data(),16);
    if(r.T>INT_MAX)return {};
    r.ok=true;g_m296_calls.fetch_add(1,std::memory_order_relaxed);
    return r;
#else
    (void) count; (void) rings_count; (void) ksegs_max; (void) lane_rows_0; (void) row0_0; (void) row0;
    (void) n; return {};
#endif
}

}  // namespace basalt::core::m296