#include "basalt/core/m315_blood_direct_load.hpp"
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
namespace basalt::core::m315 {
namespace {
std::atomic<uint64_t> count{0};
thread_local Status status=Status::Disabled;
bool fail(Status s){status=s;return false;}
#if defined(_WIN32) && defined(BLOOD_M315_DIRECT_LOAD) && BLOOD_M315_DIRECT_LOAD
using Fn=uint64_t(*)(const uint8_t*,size_t,uint8_t*,size_t,uint8_t*,size_t);
struct Api{Fn order{},stage{};uint32_t(*version)(){};int32_t(*enter)(){};void(*leave)(){};int32_t(*trap)(){};int32_t(*cdtrap)(){};};
const Api& api(){
    static const Api a=[]{
        HMODULE h=LoadLibraryExW(L"blood_m193.dll",nullptr,LOAD_LIBRARY_SEARCH_APPLICATION_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);
        if(!h)return Api{};
        Api x{reinterpret_cast<Fn>(GetProcAddress(h,"m315_direct_order_v2")),
            reinterpret_cast<Fn>(GetProcAddress(h,"m315_direct_stage_v2")),
            reinterpret_cast<uint32_t(*)()>(GetProcAddress(h,"m315_direct_load_v2_abi")),
            reinterpret_cast<int32_t(*)()>(GetProcAddress(h,"blood_thread_enter")),
            reinterpret_cast<void(*)()>(GetProcAddress(h,"blood_thread_leave")),
            reinterpret_cast<int32_t(*)()>(GetProcAddress(h,"blood_last_trap_code")),
            reinterpret_cast<int32_t(*)()>(GetProcAddress(h,"blood_cdylib_last_trap"))};
        if(!x.order||!x.stage||!x.version||!x.enter||!x.leave||!x.trap||!x.cdtrap){FreeLibrary(h);return Api{};}
        return x;
    }();return a;
}
// Keep native SEH boundaries separate from C++ unwind scopes.
Status enter(const Api& a){
    __try{
        if(a.version()!=version)return Status::BadPlan;
        return a.enter()==0?Status::Ok:Status::ThreadFail;
    }__except(EXCEPTION_EXECUTE_HANDLER){return Status::Trap;}
}
bool leave(const Api& a){
    __try{a.leave();return true;}
    __except(EXCEPTION_EXECUTE_HANDLER){return false;}
}
uint64_t invoke(const Api& a,Fn fn,const uint8_t* in,size_t ni,uint8_t* out,size_t no,uint8_t* err,size_t ne,bool& fault){
    __try{
        if(a.trap()||a.cdtrap()){fault=true;return 1;}
        const auto rc=fn(in,ni,out,no,err,ne);
        if(a.trap()||a.cdtrap())fault=true;
        return rc;
    }__except(EXCEPTION_EXECUTE_HANDLER){fault=true;return 1;}
}
template<class In,class Out>bool run(Fn fn,const In& in,const Out& expected,Out& out){
    const auto& a=api();if(!fn)return fail(Status::DllFail);
    Out candidate{};for(size_t i=0;i<candidate.size();++i)candidate[i]=~expected[i];
    std::array<uint8_t,512> err{};bool fault=false;uint64_t rc=1;
    const auto entered=enter(a);if(entered!=Status::Ok)return fail(entered);
    Status result=Status::Ok;
    try{
        rc=invoke(a,fn,reinterpret_cast<const uint8_t*>(in.data()),sizeof(in),
            reinterpret_cast<uint8_t*>(candidate.data()),sizeof(candidate),err.data(),err.size(),fault);
        if(fault)result=Status::Trap;
        else if(rc!=0)result=rc==2?Status::Unsupported:rc==3?Status::BadPlan:Status::BloodErr;
        else if(candidate!=expected)result=Status::BadPlan;
    }catch(...){result=Status::Exc;}
    // Every successful enter is paired exactly once. Even a valid candidate
    // remains private until the leave completes without a native exception.
    if(!leave(a))return fail(Status::Trap);
    if(result!=Status::Ok)return fail(result);
    out=candidate;status=Status::Ok;return true;
}
#endif
}
Status last_status(){return status;}
uint64_t m315_calls(){return count.load(std::memory_order_relaxed);}
void note_consumed(){count.fetch_add(1,std::memory_order_relaxed);}
bool blood_enabled(){
#if defined(BLOOD_M315_DIRECT_LOAD) && BLOOD_M315_DIRECT_LOAD
    const char* e=std::getenv("BLOOD_M315_DIRECT_LOAD");return e&&e[0]=='1'&&e[1]=='\0';
#else
    return false;
#endif
}
bool resolve_order(const OrderInput& in,OrderOutput& out){
    out={};if(!blood_enabled())return fail(Status::Disabled);
#if defined(_WIN32) && defined(BLOOD_M315_DIRECT_LOAD) && BLOOD_M315_DIRECT_LOAD
    try{OrderOutput expected{};if(!order_stock(in,expected))return fail(Status::Unsupported);
        return run(api().order,in,expected,out);}catch(...){return fail(Status::Exc);}
#else
    (void)in;return fail(Status::DllFail);
#endif
}
bool resolve_stage(const StageInput& in,StageOutput& out){
    out={};if(!blood_enabled())return fail(Status::Disabled);
#if defined(_WIN32) && defined(BLOOD_M315_DIRECT_LOAD) && BLOOD_M315_DIRECT_LOAD
    StageOutput expected{};if(!stage_stock(in,expected))return fail(Status::Unsupported);
    return run(api().stage,in,expected,out);
#else
    (void)in;return fail(Status::DllFail);
#endif
}
}
