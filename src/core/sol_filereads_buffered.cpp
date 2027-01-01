#include "basalt/core/sol_filereads_buffered.hpp"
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
namespace basalt::core::sol_buffered {
namespace {
std::atomic<uint64_t> plans{0},finishes{0};
thread_local Status status=Status::Disabled;
bool fail(Status s){status=s;return false;}
#if defined(_WIN32) && defined(BLOOD_SOL_FILEREADS_BUFFERED) && BLOOD_SOL_FILEREADS_BUFFERED
using Fn=uint64_t(*)(const uint8_t*,size_t,uint8_t*,size_t,uint8_t*,size_t);
struct Api{Fn plan{},finish{};uint32_t(*version)(){};int32_t(*enter)(){};void(*leave)(){};int32_t(*trap)(){};int32_t(*cdtrap)(){};};
const Api& api(){
    static const Api a=[]{
        HMODULE h=LoadLibraryExW(L"blood_m193.dll",nullptr,LOAD_LIBRARY_SEARCH_APPLICATION_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);
        if(!h)return Api{};
        Api x{reinterpret_cast<Fn>(GetProcAddress(h,"sol_filereads_buffered_plan_v1")),
            reinterpret_cast<Fn>(GetProcAddress(h,"sol_filereads_buffered_finish_v1")),
            reinterpret_cast<uint32_t(*)()>(GetProcAddress(h,"sol_filereads_buffered_v1_abi")),
            reinterpret_cast<int32_t(*)()>(GetProcAddress(h,"blood_thread_enter")),
            reinterpret_cast<void(*)()>(GetProcAddress(h,"blood_thread_leave")),
            reinterpret_cast<int32_t(*)()>(GetProcAddress(h,"blood_last_trap_code")),
            reinterpret_cast<int32_t(*)()>(GetProcAddress(h,"blood_cdylib_last_trap"))};
        if(!x.plan||!x.finish||!x.version||!x.enter||!x.leave||!x.trap||!x.cdtrap){FreeLibrary(h);return Api{};}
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
uint64_t plan_calls(){return plans.load(std::memory_order_relaxed);}
uint64_t finish_calls(){return finishes.load(std::memory_order_relaxed);}
void note_plan_consumed(){plans.fetch_add(1,std::memory_order_relaxed);}
void note_finish_consumed(){finishes.fetch_add(1,std::memory_order_relaxed);}
bool enabled(){
#if defined(BLOOD_SOL_FILEREADS_BUFFERED) && BLOOD_SOL_FILEREADS_BUFFERED
    const char* e=std::getenv("BLOOD_SOL_FILEREADS_BUFFERED");return e&&e[0]=='1'&&e[1]=='\0';
#else
    return false;
#endif
}
bool batch(const BatchInput& in,BatchOutput& out){
    out={};if(!enabled())return fail(Status::Disabled);
#if defined(_WIN32) && defined(BLOOD_SOL_FILEREADS_BUFFERED) && BLOOD_SOL_FILEREADS_BUFFERED
    try{BatchOutput expected{};if(!stock_batch(in,expected))return fail(Status::Unsupported);
        return run(api().plan,in,expected,out);}catch(...){return fail(Status::Exc);}
#else
    (void)in;return fail(Status::DllFail);
#endif
}
bool finish(const FinishInput& in,FinishOutput& out){
    out={};if(!enabled())return fail(Status::Disabled);
#if defined(_WIN32) && defined(BLOOD_SOL_FILEREADS_BUFFERED) && BLOOD_SOL_FILEREADS_BUFFERED
    FinishOutput expected{};if(!stock_finish(in,expected))return fail(Status::Unsupported);
    return run(api().finish,in,expected,out);
#else
    (void)in;return fail(Status::DllFail);
#endif
}
}
