// M321 checked synchronous staging-buffer ownership decision. No actual memory allocation here.
#include "basalt/core/m321_blood_loader_staging.hpp"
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
using basalt::core::m321::Status;
std::atomic<uint64_t> g_calls{0};
thread_local Status g_status=Status::Disabled;
bool fail(Status v){g_status=v;return false;}
#if defined(_WIN32) && defined(BLOOD_M321_LOADER_STAGING) && BLOOD_M321_LOADER_STAGING
using Fn=uint64_t(*)(const uint8_t*,size_t,uint8_t*,size_t,uint8_t*,size_t);
struct Api{Fn run{};uint32_t(*version)(){};int32_t(*enter)(){};void(*leave)(){};int32_t(*trap)(){};};
const Api& api() noexcept {
    static const Api a=[]() noexcept -> Api{
        HMODULE h=LoadLibraryExW(L"blood_m193.dll",nullptr,LOAD_LIBRARY_SEARCH_APPLICATION_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);
        if(!h)return {};
        Api x{reinterpret_cast<Fn>(GetProcAddress(h,"m321_loader_staging_plan_v2")),
              reinterpret_cast<uint32_t(*)()>(GetProcAddress(h,"m321_loader_staging_plan_v2_abi")),
              reinterpret_cast<int32_t(*)()>(GetProcAddress(h,"blood_thread_enter")),
              reinterpret_cast<void(*)()>(GetProcAddress(h,"blood_thread_leave")),
              reinterpret_cast<int32_t(*)()>(GetProcAddress(h,"blood_last_trap_code"))};
        if(!x.run||!x.version||!x.enter||!x.leave||!x.trap){FreeLibrary(h);return {};}
        return x;
    }();
    return a;
}
uint64_t call_raw(Fn f,const uint8_t* in,size_t ni,uint8_t* out,size_t no,
                  uint8_t* err,size_t ne,bool& trap) {
    __try{return f(in,ni,out,no,err,ne);}
    __except(EXCEPTION_EXECUTE_HANDLER){trap=true;return 1;}
}
uint32_t call_version(uint32_t(*f)(),bool& trap) {
    __try{return f();} __except(EXCEPTION_EXECUTE_HANDLER){trap=true;return 0;}
}
using Input=std::array<uint64_t,9>;
using Output=std::array<uint64_t,9>;
bool run(const Input& in,Output& out) {
    const auto& a=api();
    if(!a.run)return fail(Status::DllFail);
    if(a.enter()!=0)return fail(Status::ThreadFail);
    struct Exit{const Api& a;~Exit(){a.leave();}} exit{a};
    bool vt=false;
    uint32_t version=0;
    try { version=call_version(a.version,vt); } catch(...) { return fail(Status::Exc); }
    if(vt||a.trap()!=0)return fail(Status::Trap);
    if(version!=2)return fail(Status::BadPlan);
    std::array<uint8_t,512> err{};
    bool trap=false;uint64_t rc=1;
    try{rc=call_raw(a.run,reinterpret_cast<const uint8_t*>(in.data()),sizeof(in),
        reinterpret_cast<uint8_t*>(out.data()),sizeof(out),err.data(),err.size(),trap);}
    catch(...){return fail(Status::Exc);}
    if(trap||a.trap()!=0)return fail(Status::Trap);
    if(rc!=0)return fail(rc==2?Status::Unsupported:Status::BloodErr);
    return true;
}
#endif
}
namespace basalt::core::m321 {
Status last_status(){return g_status;}
uint64_t m321_calls(){return g_calls.load(std::memory_order_relaxed);}
bool blood_enabled(){
#if defined(BLOOD_M321_LOADER_STAGING) && BLOOD_M321_LOADER_STAGING
    const char* e=std::getenv("BLOOD_M321_LOADER_STAGING");
    return e&&e[0]=='1'&&e[1]=='\0';
#else
    return false;
#endif
}
bool loader_staging_plan(uint64_t n,uint64_t piece,uint64_t out_piece,bool want_pinned,bool pinned,
                         bool pinned_unavailable,uint64_t cap,uint64_t out_cap,uint64_t workers,
                         StagingPlan& p) {
    p={};
    if(!blood_enabled())return fail(Status::Disabled);
#if defined(_WIN32) && defined(BLOOD_M321_LOADER_STAGING) && BLOOD_M321_LOADER_STAGING
    constexpr uint64_t k_align=4096;
    constexpr uint64_t max=std::numeric_limits<uint64_t>::max();
    if(n==0||n>2147483647ULL||workers>2147483647ULL)return fail(Status::Unsupported);
    const uint64_t wp=want_pinned,pd=pinned,pu=pinned_unavailable;
    const uint64_t try_pinned=((wp&&pu==0)||pd)?1:0;
    const uint64_t already_sized=(workers>=n&&pd==try_pinned&&piece<=cap&&out_piece<=out_cap)?1:0;
    const uint64_t free_mode=(pd!=try_pinned||piece>cap)?2ULL:((out_piece>out_cap)?1ULL:0ULL);
    const uint64_t want_cap=free_mode==2?piece:(cap>piece?cap:piece);
    const uint64_t want_out=free_mode!=0?out_piece:(out_cap>out_piece?out_cap:out_piece);
    const uint64_t want_workers=free_mode==2?n:(workers>n?workers:n);
    if(want_cap>max-3*k_align||want_out>max-k_align)return fail(Status::Unsupported);
    const uint64_t raw_cap=want_cap+2*k_align;
    if(raw_cap>max-want_out||(raw_cap+want_out)>(max-1048575ULL)/(2*want_workers))return fail(Status::Unsupported);
    const Input in{n,piece,out_piece,wp,pd,pu,cap,out_cap,workers};Output out{};
    if(!run(in,out))return false;
    // Require the exact stock staging decision, including the keep-raw-intact conversion-only free,
    // the already-sized early return and the grown capacities.
    const Output expected{0,try_pinned,already_sized,free_mode,want_cap,want_out,want_workers,raw_cap,32103};
    if(out!=expected)return fail(Status::BadPlan);
    p={true,out[0],out[1],out[2],out[3],out[4],out[5],out[6],out[7]};
    g_status=Status::Ok;g_calls.fetch_add(1,std::memory_order_relaxed);return true;
#else
    (void)n;(void)piece;(void)out_piece;(void)want_pinned;(void)pinned;(void)pinned_unavailable;
    (void)cap;(void)out_cap;(void)workers;
    return fail(Status::DllFail);
#endif
}
}