// Checked slot-KV host decision ABI. Only values, not state/resources.
#include "basalt/core/sol_slot_kv.hpp"
#include <array>
#include <atomic>
#include <cstdlib>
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
using basalt::core::sol_slot_kv::Status;
std::atomic<uint64_t> accepted{0};
thread_local Status status=Status::Disabled;
bool fail(Status s){status=s;return false;}
#if defined(_WIN32) && defined(BLOOD_SOL_QWEN_SLOT_KV) && BLOOD_SOL_QWEN_SLOT_KV
using Fn=uint64_t(*)(const uint8_t*,size_t,uint8_t*,size_t,uint8_t*,size_t);
struct Api{Fn run{};int32_t(*enter)(){};void(*leave)(){};int32_t(*trap)(){};};
const Api& api() noexcept {
    static const Api a=[]() noexcept ->Api{
        HMODULE h=LoadLibraryExW(L"blood_m193.dll",nullptr,LOAD_LIBRARY_SEARCH_APPLICATION_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);
        if(!h)return {};
        Api x{reinterpret_cast<Fn>(GetProcAddress(h,"sol_qwen_slot_kv_plan_v1")),
              reinterpret_cast<int32_t(*)()>(GetProcAddress(h,"blood_thread_enter")),
              reinterpret_cast<void(*)()>(GetProcAddress(h,"blood_thread_leave")),
              reinterpret_cast<int32_t(*)()>(GetProcAddress(h,"blood_last_trap_code"))};
        if(!x.run||!x.enter||!x.leave||!x.trap){FreeLibrary(h);return {};}
        return x;
    }();return a;
}
uint64_t invoke(Fn f,const uint8_t* in,size_t ni,uint8_t* out,size_t no,
                uint8_t* err,size_t ne,bool& trap){
    __try{return f(in,ni,out,no,err,ne);}
    __except(EXCEPTION_EXECUTE_HANDLER){trap=true;return 1;}
}
#endif
}
namespace basalt::core::sol_slot_kv {
Status last_status(){return status;}
uint64_t calls(){return accepted.load(std::memory_order_relaxed);}
bool blood_enabled(){
#if defined(BLOOD_SOL_QWEN_SLOT_KV) && BLOOD_SOL_QWEN_SLOT_KV
    const char* e=std::getenv("BLOOD_SOL_QWEN_SLOT_KV");
    return e&&e[0]=='1'&&e[1]=='\0';
#else
    return false;
#endif
}
bool resolve(const Snapshot& s,Plan& p){
    p={};
    if(!blood_enabled())return fail(Status::Disabled);
    if(!valid(s))return fail(Status::Unsupported);
#if defined(_WIN32) && defined(BLOOD_SOL_QWEN_SLOT_KV) && BLOOD_SOL_QWEN_SLOT_KV
    const auto& a=api();
    if(!a.run)return fail(Status::DllFail);
    if(a.enter()!=0)return fail(Status::ThreadFail);
    struct Exit{const Api& a;~Exit(){a.leave();}} exit{a};
    const auto& in=s;
    std::array<uint64_t,4> out{};std::array<uint8_t,512> err{};
    bool trap=false;uint64_t rc=1;
    try{rc=invoke(a.run,reinterpret_cast<const uint8_t*>(in.data()),sizeof(in),
        reinterpret_cast<uint8_t*>(out.data()),sizeof(out),err.data(),err.size(),trap);}
    catch(...){return fail(Status::Exc);}
    if(trap||a.trap()!=0)return fail(Status::Trap);
    if(rc!=0)return fail(rc==2?Status::Unsupported:Status::BloodErr);
    // Wrong actions could erase an existing slot or skip a read/cleanup:
    // validate the exact legal decision before dispatching any side effect.
    const auto want=stock(s);
    if(out[0]!=0||out[1]!=uint64_t(want.action)||out[2]!=want.value||out[3]!=marker)
        return fail(Status::BadPlan);
    p={static_cast<Action>(out[1]),out[2]};
    status=Status::Ok;accepted.fetch_add(1,std::memory_order_relaxed);return true;
#else
    (void)s;return fail(Status::DllFail);
#endif
}
}
