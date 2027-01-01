// Checked ERNIE55 host allocation plans; CUDA and actual owner writes stay in the session.
#include "basalt/core/mf65_ernie55_session_init_card_host.hpp"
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
using basalt::core::mf65::Status;
std::atomic<uint64_t> g_calls{0};
thread_local Status g_status=Status::Disabled;
bool fail(Status v){g_status=v;return false;}
#if defined(_WIN32) && defined(BLOOD_MF65_ERNIE55_SESSION_INIT_CARD_HOST) && BLOOD_MF65_ERNIE55_SESSION_INIT_CARD_HOST
using Fn=uint64_t(*)(const uint8_t*,size_t,uint8_t*,size_t,uint8_t*,size_t);
struct Api{Fn run{};uint32_t(*version)(){};int32_t(*enter)(){};void(*leave)(){};int32_t(*trap)(){};int32_t(*cdtrap)(){};};
const Api& api() noexcept {
    static const Api a=[]() noexcept -> Api{
        HMODULE h=LoadLibraryExW(L"blood_m193.dll",nullptr,LOAD_LIBRARY_SEARCH_APPLICATION_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);
        if(!h)return {};
        Api x{reinterpret_cast<Fn>(GetProcAddress(h,"mf65_ernie55_session_init_card_host_v2")),
              reinterpret_cast<uint32_t(*)()>(GetProcAddress(h,"mf65_ernie55_session_init_card_host_v2_abi")),
              reinterpret_cast<int32_t(*)()>(GetProcAddress(h,"blood_thread_enter")),
              reinterpret_cast<void(*)()>(GetProcAddress(h,"blood_thread_leave")),
              reinterpret_cast<int32_t(*)()>(GetProcAddress(h,"blood_last_trap_code")),
              reinterpret_cast<int32_t(*)()>(GetProcAddress(h,"blood_cdylib_last_trap"))};
        if(!x.run||!x.version||!x.enter||!x.leave||!x.trap||!x.cdtrap){FreeLibrary(h);return {};}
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
using basalt::core::mf65::Input;
using basalt::core::mf65::Output;
bool run(const Input& in,Output& out) {
    const auto& a=api();
    if(!a.run)return fail(Status::DllFail);
    if(a.enter()!=0)return fail(Status::ThreadFail);
    struct Exit{const Api& a;~Exit(){a.leave();}} exit{a};
    bool vt=false;
    uint32_t version=0;
    try { version=call_version(a.version,vt); } catch(...) { return fail(Status::Exc); }
    if(vt||a.trap()!=0||a.cdtrap()!=0)return fail(Status::Trap);
    if(version!=2)return fail(Status::BadPlan);
    std::array<uint8_t,512> err{};
    bool trap=false;uint64_t rc=1;
    try{rc=call_raw(a.run,reinterpret_cast<const uint8_t*>(in.data()),sizeof(in),
        reinterpret_cast<uint8_t*>(out.data()),sizeof(out),err.data(),err.size(),trap);}
    catch(...){return fail(Status::Exc);}
    if(trap||a.trap()!=0||a.cdtrap()!=0)return fail(Status::Trap);
    if(rc!=0)return fail(rc==2?Status::Unsupported:Status::BloodErr);
    return true;
}
#endif
}
namespace basalt::core::mf65 {
Status last_status(){return g_status;}
uint64_t calls(){return g_calls.load(std::memory_order_relaxed);}
void note_consumed(){g_calls.fetch_add(1,std::memory_order_relaxed);}
bool blood_enabled(){
#if defined(BLOOD_MF65_ERNIE55_SESSION_INIT_CARD_HOST) && BLOOD_MF65_ERNIE55_SESSION_INIT_CARD_HOST
    const char* e=std::getenv("BLOOD_MF65_ERNIE55_SESSION_INIT_CARD_HOST");
    return e&&e[0]=='1'&&e[1]=='\0';
#else
    return false;
#endif
}
bool resolve(const Input& in,const Output& expected,Plan& plan) {
    plan={};
    if(!blood_enabled())return fail(Status::Disabled);
#if defined(_WIN32) && defined(BLOOD_MF65_ERNIE55_SESSION_INIT_CARD_HOST) && BLOOD_MF65_ERNIE55_SESSION_INIT_CARD_HOST
    Output verify{},out{};
    if(!stock(in,verify)||verify!=expected)return fail(Status::Unsupported);
    // Pre-poison every word: missing/partial output must not look valid.
    for(size_t i=0;i<out.size();++i)out[i]=~expected[i];
    if(!run(in,out))return false;
    // Compare every word before exposing any count or index.
    if(out!=expected)return fail(Status::BadPlan);
    plan={out[3],out[4],out[5],true};
    g_status=Status::Ok;return true;
#else
    (void)in;(void)expected;return fail(Status::DllFail);
#endif
}
}
