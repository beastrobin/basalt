// M320 checked synchronous file-open / handle-cache / ownership decision. No actual IO or ownership here.
#include "basalt/core/m320_blood_loader_file_open.hpp"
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
using basalt::core::m320::Status;
std::atomic<uint64_t> g_calls{0};
thread_local Status g_status=Status::Disabled;
bool fail(Status v){g_status=v;return false;}
#if defined(_WIN32) && defined(BLOOD_M320_LOADER_FILE_OPEN) && BLOOD_M320_LOADER_FILE_OPEN
using Fn=uint64_t(*)(const uint8_t*,size_t,uint8_t*,size_t,uint8_t*,size_t);
struct Api{Fn run{};int32_t(*enter)(){};void(*leave)(){};int32_t(*trap)(){};};
const Api& api() noexcept {
    static const Api a=[]() noexcept -> Api{
        HMODULE h=LoadLibraryExW(L"blood_m193.dll",nullptr,LOAD_LIBRARY_SEARCH_APPLICATION_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);
        if(!h)return {};
        Api x{reinterpret_cast<Fn>(GetProcAddress(h,"m320_loader_file_open_plan")),
              reinterpret_cast<int32_t(*)()>(GetProcAddress(h,"blood_thread_enter")),
              reinterpret_cast<void(*)()>(GetProcAddress(h,"blood_thread_leave")),
              reinterpret_cast<int32_t(*)()>(GetProcAddress(h,"blood_last_trap_code"))};
        if(!x.run||!x.enter||!x.leave||!x.trap){FreeLibrary(h);return {};}
        return x;
    }();
    return a;
}
uint64_t call_raw(Fn f,const uint8_t* in,size_t ni,uint8_t* out,size_t no,
                  uint8_t* err,size_t ne,bool& trap) {
    __try{return f(in,ni,out,no,err,ne);}
    __except(EXCEPTION_EXECUTE_HANDLER){trap=true;return 1;}
}
using Input=std::array<uint64_t,5>;
using Output=std::array<uint64_t,8>;
bool run(const Input& in,Output& out) {
    const auto& a=api();
    if(!a.run)return fail(Status::DllFail);
    if(a.enter()!=0)return fail(Status::ThreadFail);
    struct Exit{const Api& a;~Exit(){a.leave();}} exit{a};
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
namespace basalt::core::m320 {
Status last_status(){return g_status;}
uint64_t m320_calls(){return g_calls.load(std::memory_order_relaxed);}
bool blood_enabled(){
#if defined(BLOOD_M320_LOADER_FILE_OPEN) && BLOOD_M320_LOADER_FILE_OPEN
    const char* e=std::getenv("BLOOD_M320_LOADER_FILE_OPEN");
    return e&&e[0]=='1'&&e[1]=='\0';
#else
    return false;
#endif
}
bool loader_file_open_plan(bool has_fd,bool allow_direct,bool cached,bool direct_ok,bool buffered_ok,
                           OpenPlan& p) {
    p={};
    if(!blood_enabled())return fail(Status::Disabled);
#if defined(_WIN32) && defined(BLOOD_M320_LOADER_FILE_OPEN) && BLOOD_M320_LOADER_FILE_OPEN
    // The descriptor results are measured by the consumer's actual open_unbuffered / open_fd_utf8 /
    // caller-fd calls; the plan decides ownership, outright failure and the unbuffered invariant.
    const uint64_t hf=has_fd,ad=allow_direct,ca=cached,dk=direct_ok,bk=buffered_ok;
    const uint64_t both_failed=(dk==0&&bk==0)?1:0;
    const uint64_t open_ok=1-both_failed;
    const uint64_t all_direct_broken=(dk==0)?1:0;
    const Input in{hf,ad,ca,dk,bk};Output out{};
    if(!run(in,out))return false;
    // Require the exact stock decision, including the caller-owned vs Loader-owned buffered role and
    // the outright-failure / unbuffered-invariant semantics.
    const Output expected{0,hf,1-hf,both_failed,open_ok,all_direct_broken,ca,32002};
    if(out!=expected)return fail(Status::BadPlan);
    p={true,out[0],out[1],out[2],out[3],out[4],out[5],out[6]};
    g_status=Status::Ok;g_calls.fetch_add(1,std::memory_order_relaxed);return true;
#else
    (void)has_fd;(void)allow_direct;(void)cached;(void)direct_ok;(void)buffered_ok;
    return fail(Status::DllFail);
#endif
}
}