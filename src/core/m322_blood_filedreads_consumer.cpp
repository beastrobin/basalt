// M322 checked synchronous FileReads consumer mark-movement decision. No actual state writes or IO here.
#include "basalt/core/m322_blood_filedreads_consumer.hpp"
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
using basalt::core::m322::Status;
std::atomic<uint64_t> g_calls{0};
thread_local Status g_status=Status::Disabled;
bool fail(Status v){g_status=v;return false;}
#if defined(_WIN32) && defined(BLOOD_M322_FILEREADS_CONSUMER) && BLOOD_M322_FILEREADS_CONSUMER
using Fn=uint64_t(*)(const uint8_t*,size_t,uint8_t*,size_t,uint8_t*,size_t);
struct Api{Fn run{};int32_t(*enter)(){};void(*leave)(){};int32_t(*trap)(){};};
const Api& api() noexcept {
    static const Api a=[]() noexcept -> Api{
        HMODULE h=LoadLibraryExW(L"blood_m193.dll",nullptr,LOAD_LIBRARY_SEARCH_APPLICATION_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);
        if(!h)return {};
        Api x{reinterpret_cast<Fn>(GetProcAddress(h,"m322_filedreads_consumer_plan_v2")),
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
// Versioned exact 8+16*n input and 56-byte output.
using Input=std::array<uint64_t,129>;
using Output=std::array<uint64_t,7>;
bool run(const Input& in,size_t ni,Output& out) {
    const auto& a=api();
    if(!a.run)return fail(Status::DllFail);
    if(a.enter()!=0)return fail(Status::ThreadFail);
    struct Exit{const Api& a;~Exit(){a.leave();}} exit{a};
    std::array<uint8_t,512> err{};
    bool trap=false;uint64_t rc=1;
    try{rc=call_raw(a.run,reinterpret_cast<const uint8_t*>(in.data()),ni,
        reinterpret_cast<uint8_t*>(out.data()),sizeof(out),err.data(),err.size(),trap);}
    catch(...){return fail(Status::Exc);}
    if(trap||a.trap()!=0)return fail(Status::Trap);
    if(rc!=0)return fail(rc==2?Status::Unsupported:Status::BloodErr);
    return true;
}
#endif
}
namespace basalt::core::m322 {
Status last_status(){return g_status;}
uint64_t m322_calls(){return g_calls.load(std::memory_order_relaxed);}
bool blood_enabled(){
#if defined(BLOOD_M322_FILEREADS_CONSUMER) && BLOOD_M322_FILEREADS_CONSUMER
    const char* e=std::getenv("BLOOD_M322_FILEREADS_CONSUMER");
    return e&&e[0]=='1'&&e[1]=='\0';
#else
    return false;
#endif
}
bool filereads_consumer_plan(uint64_t n,const uint64_t* state,const uint64_t* reading,ConsumerMarkPlan& p) {
    p={};
    if(!blood_enabled())return fail(Status::Disabled);
#if defined(_WIN32) && defined(BLOOD_M322_FILEREADS_CONSUMER) && BLOOD_M322_FILEREADS_CONSUMER
    const auto stock=stock_mark(n,state,reading);
    if(!stock.ok)return fail(Status::Unsupported);
    Input in{};
    in[0]=n;
    // Do not read input state for inactive or post-failure entries.
    for(uint64_t i=0;i<stock.processed;i++){
        in[2+i*2]=reading[i];
        if(reading[i])in[1+i*2]=state[i];
    }
    Output out{};
    if(!run(in,8+n*16,out))return false;
    const Output expected{0,stock.count,stock.first_pending_entry,stock.failed,
                          stock.processed,stock.ready_mask,32212};
    if(out!=expected)return fail(Status::BadPlan);
    p={true,out[0],out[1],out[2],out[3],out[4],out[5]};
    g_status=Status::Ok;g_calls.fetch_add(1,std::memory_order_relaxed);return true;
#else
    (void)n;(void)state;(void)reading;
    return fail(Status::DllFail);
#endif
}
}
