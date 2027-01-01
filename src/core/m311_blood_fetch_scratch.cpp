// M311 checked v2 fetch-scratch planner bridge. No device calls.
#include "basalt/core/m311_blood_fetch_scratch.hpp"
#include <array>
#include <atomic>
#include <cstdlib>
#include <limits>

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
using basalt::core::m311::Status;
using Input = std::array<uint64_t, 11>;
using Output = std::array<uint64_t, 10>;
std::atomic<uint64_t> g_calls{0};
thread_local Status g_status = Status::DllFail;
#if defined(_WIN32) && defined(BLOOD_M311_FETCH_SCRATCH) && BLOOD_M311_FETCH_SCRATCH
using Fn = uint64_t (*)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
struct Api {
    Fn run{};
    int32_t (*enter)(){};
    void (*leave)(){};
    int32_t (*trap)(){};
};
const Api& load() noexcept {
    static const Api api = []() noexcept -> Api {
        HMODULE h = LoadLibraryExW(L"blood_m193.dll", nullptr,
                                  LOAD_LIBRARY_SEARCH_APPLICATION_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!h) return {};
        Api a{reinterpret_cast<Fn>(GetProcAddress(h,"m311_fetch_scratch_plan_v2")),
              reinterpret_cast<int32_t(*)()>(GetProcAddress(h,"blood_thread_enter")),
              reinterpret_cast<void(*)()>(GetProcAddress(h,"blood_thread_leave")),
              reinterpret_cast<int32_t(*)()>(GetProcAddress(h,"blood_last_trap_code"))};
        if (!a.run || !a.enter || !a.leave || !a.trap) { FreeLibrary(h); return {}; }
        return a;
    }();
    return api;
}
uint64_t call_raw(Fn f,const uint8_t* in,size_t in_n,uint8_t* out,size_t out_n,
                  uint8_t* err,size_t err_n,bool& native_trap) {
    __try { return f(in,in_n,out,out_n,err,err_n); }
    __except(EXCEPTION_EXECUTE_HANDLER) { native_trap=true; return 1; }
}
#endif
bool fail(Status s) { g_status=s; return false; }
bool run(const Input& in, Output& out) {
#if defined(_WIN32) && defined(BLOOD_M311_FETCH_SCRATCH) && BLOOD_M311_FETCH_SCRATCH
    const auto& api=load();
    if (!api.run) return fail(Status::DllFail);
    if (api.enter()!=0) return fail(Status::ThreadFail);
    struct ThreadExit { const Api& a; ~ThreadExit(){a.leave();} } exit{api};
    std::array<uint8_t,512> err{};
    uint64_t rc=1;
    bool native_trap=false;
    try {
        rc=call_raw(api.run,reinterpret_cast<const uint8_t*>(in.data()),sizeof(in),
                   reinterpret_cast<uint8_t*>(out.data()),sizeof(out),err.data(),err.size(),native_trap);
    } catch (...) { return fail(Status::Exc); }
    if (native_trap || api.trap()!=0) return fail(Status::Trap);
    if (rc!=0) return fail(rc==2?Status::Unsupported:Status::BloodErr);
    if (out[9]!=31102u) return fail(Status::Truncated);
    return true;
#else
    (void)in; (void)out; return fail(Status::DllFail);
#endif
}
} // namespace

namespace basalt::core::m311 {
bool blood_enabled() {
#if defined(BLOOD_M311_FETCH_SCRATCH) && BLOOD_M311_FETCH_SCRATCH
    const char* e=std::getenv("BLOOD_M311_FETCH_SCRATCH");
    return e && e[0]=='1' && e[1]=='\0';
#else
    return false;
#endif
}
Status last_status() { return g_status; }
uint64_t m311_calls() { return g_calls.load(std::memory_order_relaxed); }

bool fetch_scratch_plan(uint64_t free_b, uint64_t free_floor, bool after_reclaim,
                        uint64_t fetch_scratch, uint64_t max_blob, uint64_t admit_uses,
                        bool direct_vram_ssd, bool diag_tier_frozen, uint64_t cover,
                        bool reads_open, bool fetch_spill_hits, Result& r) {
    r={};
    if (!blood_enabled()) return fail(Status::Disabled);
    const Input in{free_b,free_floor,uint64_t(after_reclaim),fetch_scratch,max_blob,admit_uses,
                   uint64_t(direct_vram_ssd),uint64_t(diag_tier_frozen),cover,uint64_t(reads_open),
                   uint64_t(fetch_spill_hits)};
    Output out{};
    if (!run(in,out)) return false;
    const Result candidate{true,out[0],out[1],out[2],out[3],out[4],out[5],out[6],out[7],out[8]};
    if (candidate.code>1) return fail(Status::BadPlan);
    // Only an exact supported budget snapshot and structurally valid allocation
    // can control the consumer. In particular, there are exactly two CUDA events.
    const bool pregate=fetch_scratch==0 || max_blob==0 || direct_vram_ssd ||
        diag_tier_frozen || cover==0 || (reads_open && !fetch_spill_hits);
    uint64_t headroom=0, keep=0, avail=0, want=0, min_bank=0;
    bool early=pregate;
    const auto max_u=std::numeric_limits<uint64_t>::max();
    if(!early) {
        headroom=after_reclaim?(64ull<<20):(192ull<<20);
        if(free_floor>max_u-headroom)return fail(Status::Unsupported);
        keep=free_floor+headroom;
        early=free_b<=keep;
    }
    if(!early) {
        avail=free_b-keep;
        if(fetch_scratch>max_u/max_blob)return fail(Status::Unsupported);
        want=(fetch_scratch*max_blob)&~uint64_t(255u);
        early=want<max_blob;
    }
    if(!early) {
        if(max_blob>max_u/4 || want>max_u/2)return fail(Status::Unsupported);
        const uint64_t four=4*max_blob;
        min_bank=want<four?want:four;
        early=avail<min_bank;
    }
    if(candidate.headroom!=headroom || candidate.keep!=keep || candidate.avail!=avail ||
       candidate.want_bank!=want || candidate.min_bank!=min_bank ||
       (candidate.code==1)!=early)return fail(Status::BadPlan);
    if(early) {
        if(candidate.banks || candidate.bank_bytes || candidate.total_alloc)
            return fail(Status::BadPlan);
    } else {
        if(candidate.banks<1 || candidate.banks>2 || !candidate.bank_bytes ||
           (candidate.bank_bytes&255u)!=0 || candidate.bank_bytes<max_blob ||
           candidate.bank_bytes>avail/candidate.banks ||
           candidate.bank_bytes>std::numeric_limits<size_t>::max()/candidate.banks ||
           candidate.total_alloc!=candidate.banks*candidate.bank_bytes)
            return fail(Status::BadPlan);
    }
    r=candidate;
    g_status=Status::Ok;
    g_calls.fetch_add(1,std::memory_order_relaxed);
    return true;
}
} // namespace basalt::core::m311
