// M323 checked synchronous Loader::run task acquisition dispatch decision. No actual atomics or IO here.
#include "basalt/core/m323_blood_loader_task_dispatch.hpp"
#include "loader_task_acquire.hpp"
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
using basalt::core::m323::Status;
std::atomic<uint64_t> g_calls{0};
thread_local Status g_status=Status::Disabled;
bool fail(Status v){g_status=v;return false;}
#if defined(_WIN32) && defined(BLOOD_M323_LOADER_TASK_DISPATCH) && BLOOD_M323_LOADER_TASK_DISPATCH
using Fn=uint64_t(*)(const uint8_t*,size_t,uint8_t*,size_t,uint8_t*,size_t);
struct Api{Fn run{};int32_t(*enter)(){};void(*leave)(){};int32_t(*trap)(){};};
const Api& api() noexcept {
    static const Api a=[]() noexcept -> Api{
        HMODULE h=LoadLibraryExW(L"blood_m193.dll",nullptr,LOAD_LIBRARY_SEARCH_APPLICATION_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);
        if(!h)return {};
        Api x{reinterpret_cast<Fn>(GetProcAddress(h,"m323_loader_task_dispatch_plan_v2")),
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
using Input=std::array<uint64_t,8>;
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
namespace basalt::core::m323 {
Status last_status(){return g_status;}
uint64_t m323_calls(){return g_calls.load(std::memory_order_relaxed);}
bool blood_enabled(){
#if defined(BLOOD_M323_LOADER_TASK_DISPATCH) && BLOOD_M323_LOADER_TASK_DISPATCH
    const char* e=std::getenv("BLOOD_M323_LOADER_TASK_DISPATCH");
    return e&&e[0]=='1'&&e[1]=='\0';
#else
    return false;
#endif
}
bool loader_task_dispatch_plan(uint64_t wi,uint64_t n_workers,uint64_t k_ram_first,uint64_t device_tasks,
                               bool is_device_round,uint64_t next_load,TaskDispatchPlan& p) {
    p={};
    if(!blood_enabled())return fail(Status::Disabled);
    if(!loader_task_acquire::valid_worker(wi,n_workers,k_ram_first))return fail(Status::Unsupported);
#if defined(_WIN32) && defined(BLOOD_M323_LOADER_TASK_DISPATCH) && BLOOD_M323_LOADER_TASK_DISPATCH
    const uint64_t dr=is_device_round?1:0;
    const uint64_t device_round=(dr&&device_tasks>0)?1:0;
    const uint64_t ram_first_worker=(k_ram_first<=n_workers/2&&wi>=n_workers-k_ram_first)?1:0;
    const uint64_t device_tasks_remain=(next_load<device_tasks)?1:0;
    const uint64_t path=device_round==0?0:((ram_first_worker&&device_tasks_remain)?1:2);
    const Input in{2,wi,n_workers,k_ram_first,device_tasks,dr,next_load,0};Output out{};
    if(!run(in,out))return false;
    // Require the exact stock dispatch decision, including the RAM-first early path and the
    // device-round / device-tasks-remain gates.
    const Output expected{2,0,path,ram_first_worker,device_round,device_tasks_remain,0,32312};
    if(out!=expected)return fail(Status::BadPlan);
    p={true,out[1],out[2],out[3],out[4],out[5]};
    g_status=Status::Ok;g_calls.fetch_add(1,std::memory_order_relaxed);return true;
#else
    (void)wi;(void)n_workers;(void)k_ram_first;(void)device_tasks;(void)is_device_round;(void)next_load;
    return fail(Status::DllFail);
#endif
}
}