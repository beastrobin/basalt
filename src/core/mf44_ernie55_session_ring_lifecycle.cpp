// MF44 ERNIE55 ring lifecycle: validated per-call Blood ABI, immutable once
// loaded, each foreign thread registered during the actual dispatch.
#include "basalt/core/mf44_ernie55_session_ring_lifecycle.hpp"
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <mutex>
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
using basalt::core::mf44::Mf44Status;
std::atomic<uint64_t> g_calls{0};
thread_local Mf44Status g_status = Mf44Status::Disabled;
#ifdef _WIN32
using Fn = uint64_t(*)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
using Enter = int32_t(*)();
using Leave = void(*)();
using Trap = int32_t(*)();
struct Abi { Fn fn{}; Enter enter{}; Leave leave{}; Trap trap{}, cdylib_trap{}; };
Abi g_abi;
std::once_flag g_once;
void load() {
    const HMODULE h = LoadLibraryA("blood_m193.dll");
    if (!h) return;
    // Keep the module loaded for process lifetime; publish only the complete ABI.
    Abi a{reinterpret_cast<Fn>(GetProcAddress(h,"mf44_ernie55_session_ring_lifecycle")),
          reinterpret_cast<Enter>(GetProcAddress(h,"blood_thread_enter")),
          reinterpret_cast<Leave>(GetProcAddress(h,"blood_thread_leave")),
          reinterpret_cast<Trap>(GetProcAddress(h,"blood_last_trap_code")),
          reinterpret_cast<Trap>(GetProcAddress(h,"blood_cdylib_last_trap"))};
    if (a.fn && a.enter && a.leave && a.trap && a.cdylib_trap) g_abi = a;
    else FreeLibrary(h);
}
struct Registration {
    Leave leave;
    ~Registration() { if (leave) leave(); }
};
#endif
uint64_t refuse(Mf44Status s) { g_status = s; return 0; }
uint64_t run(uint64_t expected, std::initializer_list<uint64_t> words) {
    if (!basalt::core::mf44::blood_mf44_enabled()) return refuse(Mf44Status::Disabled);
#ifdef _WIN32
    try { std::call_once(g_once, load); } catch (...) { return refuse(Mf44Status::DllFail); }
    if (!g_abi.fn) return refuse(Mf44Status::DllFail);
    if (words.size() == 0 || words.size() > 5) return refuse(Mf44Status::Truncated);
    std::array<uint64_t,5> in{};
    std::copy(words.begin(),words.end(),in.begin());
    // Every byte differs from the only valid output. A false rc=0, no output
    // or partly written output cannot accidentally pass validation.
    uint64_t out = ~expected;
    std::array<uint8_t,512> err{};
    try {
        if (g_abi.enter() != 0) return refuse(Mf44Status::ThreadFail);
        Registration guard{g_abi.leave};
        const uint64_t rc = g_abi.fn(reinterpret_cast<const uint8_t*>(in.data()), words.size()*8,
                           reinterpret_cast<uint8_t*>(&out),sizeof(out),err.data(),err.size());
        // Trap zero sentinel is distinct from a successful zero result. Inspect
        // the thread-local trap while the caller is still registered.
        if (g_abi.trap()!=0 || g_abi.cdylib_trap()!=0) return refuse(Mf44Status::Trap);
        if (rc == 2) return refuse(Mf44Status::Unsupported);
        if (rc != 0) return refuse(Mf44Status::BloodErr);
        if (out != expected) return refuse(Mf44Status::InvalidOutput);
    } catch (...) { return refuse(Mf44Status::Exc); }
    g_status = Mf44Status::Ok;
    g_calls.fetch_add(1,std::memory_order_relaxed);
    return out;
#else
    (void) expected; (void) words;
    return refuse(Mf44Status::DllFail);
#endif
}
}
namespace basalt::core::mf44 {
bool blood_mf44_enabled() {
    const char* e=std::getenv("BLOOD_MF44_ERNIE55_SESSION_RING_LIFECYCLE");
    return e && std::strcmp(e,"1")==0;
}
Mf44Status last_status(){return g_status;}
uint64_t call_count(){return g_calls.load(std::memory_order_relaxed);}
uint64_t blood_ring_target_cap_ram_only(uint64_t want,uint64_t lo,uint64_t hi,uint64_t stage){
    uint64_t v=0;if(!stock_target(want,lo,hi,stage,v))return refuse(Mf44Status::Unsupported);
    return run(v,{0,want,lo,hi,stage});
}
uint64_t blood_ring_open_fit(uint64_t free_b,uint64_t floor,uint64_t past,uint64_t stride){
    uint64_t v=0;if(!stock_fit(free_b,floor,past,stride,v))return refuse(Mf44Status::Unsupported);
    return run(v,{1,free_b,floor,past,stride});
}
uint64_t blood_ring_open_cap_clamp(uint64_t want,uint64_t hi,uint64_t lo){
    uint64_t v=0;if(!stock_clamp(want,hi,lo,v))return refuse(Mf44Status::Unsupported);
    return run(v,{2,want,hi,lo});
}
uint64_t blood_ring_copy_slot(uint64_t moe){return run(stock_slot(moe),{3,moe});}
uint64_t blood_ring_copy_ram_first(uint64_t local,uint64_t cap){return run(stock_ram_first(local,cap),{4,local,cap});}
uint64_t blood_ring_start_valid(int64_t moe,int64_t n){return run(stock_start(moe,n),{5,(uint64_t)moe,(uint64_t)n});}
uint64_t blood_ring_ahead_valid(uint64_t ring,uint64_t rows,uint64_t min_rows){
    if(ring>1)return refuse(Mf44Status::Unsupported);
    return run(stock_ahead(ring,rows,min_rows),{6,ring,rows,min_rows});
}
}  // namespace basalt::core::mf44
