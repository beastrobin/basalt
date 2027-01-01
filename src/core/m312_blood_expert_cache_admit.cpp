// Checked expert-cache host plans; device and residency ownership remain in ExpertCache.
#include "basalt/core/m312_blood_expert_cache_admit.hpp"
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
using basalt::core::m312::Status;
std::atomic<uint64_t> g_calls{0};
thread_local Status g_status=Status::Disabled;
bool fail(Status v){g_status=v;return false;}
#if defined(_WIN32) && defined(BLOOD_M312_EXPERT_CACHE_ADMIT) && BLOOD_M312_EXPERT_CACHE_ADMIT
using Fn=uint64_t(*)(const uint8_t*,size_t,uint8_t*,size_t,uint8_t*,size_t);
struct Api{Fn run{};uint32_t(*version)(){};int32_t(*enter)(){};void(*leave)(){};int32_t(*trap)(){};};
const Api& api() noexcept {
    static const Api a=[]() noexcept -> Api{
        HMODULE h=LoadLibraryExW(L"blood_m193.dll",nullptr,LOAD_LIBRARY_SEARCH_APPLICATION_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);
        if(!h)return {};
        Api x{reinterpret_cast<Fn>(GetProcAddress(h,"m312_expert_cache_admit_plan_v3")),
              reinterpret_cast<uint32_t(*)()>(GetProcAddress(h,"m312_expert_cache_admit_plan_v3_abi")),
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
using basalt::core::m312::Input;
using basalt::core::m312::Output;
bool run(const Input& in,Output& out) {
    const auto& a=api();
    if(!a.run)return fail(Status::DllFail);
    if(a.enter()!=0)return fail(Status::ThreadFail);
    struct Exit{const Api& a;~Exit(){a.leave();}} exit{a};
    bool vt=false;
    uint32_t version=0;
    try { version=call_version(a.version,vt); } catch(...) { return fail(Status::Exc); }
    if(vt||a.trap()!=0)return fail(Status::Trap);
    if(version!=3)return fail(Status::BadPlan);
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
namespace basalt::core::m312 {
Status last_status(){return g_status;}
uint64_t calls(){return g_calls.load(std::memory_order_relaxed);}
bool blood_enabled(){
#if defined(BLOOD_M312_EXPERT_CACHE_ADMIT) && BLOOD_M312_EXPERT_CACHE_ADMIT
    const char* e=std::getenv("BLOOD_M312_EXPERT_CACHE_ADMIT");
    return e&&e[0]=='1'&&e[1]=='\0';
#else
    return false;
#endif
}
bool resolve(const Input& in,Plan& plan) {
    plan={};
    if(!blood_enabled())return fail(Status::Disabled);
#if defined(_WIN32) && defined(BLOOD_M312_EXPERT_CACHE_ADMIT) && BLOOD_M312_EXPERT_CACHE_ADMIT
    Output expected{},out{};
    if(!stock(in,expected))return fail(Status::Unsupported);
    if(!run(in,out))return false;
    // Compare every word before exposing any count or index.
    if(out!=expected)return fail(Status::BadPlan);
    plan.result=out[3];plan.next=out[4];plan.admitted=out[5];plan.cursor=out[6];plan.write=out[7];
    std::copy(out.begin()+out_data,out.end(),plan.slots.begin());
    g_status=Status::Ok;g_calls.fetch_add(1,std::memory_order_relaxed);return true;
#else
    (void)in;return fail(Status::DllFail);
#endif
}
}
