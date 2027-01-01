#include "basalt/core/glm_ring_route.hpp"
#include <atomic>
#include <array>
#include <cstdlib>
#include <cstring>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
namespace basalt::core::glm_ring {
static std::atomic<uint64_t> count{0};
uint64_t calls(){return count.load();}
void note_consumed(){count.fetch_add(1,std::memory_order_relaxed);}
bool enabled(){
#if defined(BLOOD_GLM_RING_ROUTE) && BLOOD_GLM_RING_ROUTE
    const char* e=std::getenv("BLOOD_GLM_RING_ROUTE");return e&&std::strcmp(e,"1")==0;
#else
    return false;
#endif
}
#if defined(_WIN32) && defined(BLOOD_GLM_RING_ROUTE) && BLOOD_GLM_RING_ROUTE
using Fn=uint64_t(*)(const uint8_t*,size_t,uint8_t*,size_t,uint8_t*,size_t);
struct Api { Fn fn{};uint32_t(*version)(){};int32_t(*enter)(){};void(*leave)(){};int32_t(*trap)(){};int32_t(*cdtrap)(){}; };
static const Api& api(){
    static const Api a=[]{
        auto h=LoadLibraryExW(L"blood_m193.dll",nullptr,LOAD_LIBRARY_SEARCH_APPLICATION_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);
        if(!h)return Api{};
        Api x{reinterpret_cast<Fn>(GetProcAddress(h,"glm_ring_route_v1")),
            reinterpret_cast<uint32_t(*)()>(GetProcAddress(h,"glm_ring_route_v1_abi")),
            reinterpret_cast<int32_t(*)()>(GetProcAddress(h,"blood_thread_enter")),
            reinterpret_cast<void(*)()>(GetProcAddress(h,"blood_thread_leave")),
            reinterpret_cast<int32_t(*)()>(GetProcAddress(h,"blood_last_trap_code")),
            reinterpret_cast<int32_t(*)()>(GetProcAddress(h,"blood_cdylib_last_trap"))};
        if(!x.fn||!x.version||!x.enter||!x.leave||!x.trap||!x.cdtrap){FreeLibrary(h);return Api{};}
        return x;
    }();return a;
}
static bool enter(const Api& a){
    __try{return a.version()==1&&a.enter()==0;}
    __except(EXCEPTION_EXECUTE_HANDLER){return false;}
}
static bool leave(const Api& a){
    __try{a.leave();return true;}
    __except(EXCEPTION_EXECUTE_HANDLER){return false;}
}
static bool invoke(const Api& a,const Words& in,Words& out,uint8_t* err,size_t n) {
    __try {
        if(a.version()!=1||a.trap()||a.cdtrap())return false;
        const auto rc=a.fn(reinterpret_cast<const uint8_t*>(in.data()),in.size()*sizeof(uint64_t),reinterpret_cast<uint8_t*>(out.data()),out.size()*sizeof(uint64_t),err,n);
        return rc==0&&!a.trap()&&!a.cdtrap();
    } __except(EXCEPTION_EXECUTE_HANDLER) {return false;}
}
#endif
bool blood(const Words& in,const Words& expected,Words& out){
#if defined(_WIN32) && defined(BLOOD_GLM_RING_ROUTE) && BLOOD_GLM_RING_ROUTE
    auto& a=api();if(!a.fn)return false;
    Words candidate(expected.size());
    for(size_t i=0;i<candidate.size();++i)candidate[i]=~expected[i];
    std::array<uint8_t,512> err{};
    if(!enter(a))return false;
    bool ok=false;
    try{ok=invoke(a,in,candidate,err.data(),err.size())&&candidate==expected;}catch(...){}
    if(!leave(a)||!ok)return false;
    out=std::move(candidate);return true;
#else
    (void)in;(void)expected;(void)out;return false;
#endif
}
}
