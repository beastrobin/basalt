#include "basalt/core/mf_mistral_kv_owner.hpp"
#include <atomic>
#include <cstdlib>
#include <cstring>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
namespace basalt::core::mf_mistral_kv {
static std::atomic<uint64_t> count{0};
uint64_t calls(){return count.load();}
bool enabled(){
#if defined(BLOOD_MF_MISTRAL_KV_OWNER) && BLOOD_MF_MISTRAL_KV_OWNER
    const char* e=std::getenv("BLOOD_MF_MISTRAL_KV_OWNER");return e&&std::strcmp(e,"1")==0;
#else
    return false;
#endif
}
#if defined(_WIN32) && defined(BLOOD_MF_MISTRAL_KV_OWNER) && BLOOD_MF_MISTRAL_KV_OWNER
using Fn=uint64_t(*)(const uint8_t*,size_t,uint8_t*,size_t,uint8_t*,size_t);
struct Api {Fn fn{};uint32_t(*version)(){};int32_t(*enter)(){};void(*leave)(){};int32_t(*trap)(){};int32_t(*cdtrap)(){};};
static const Api& api(){
    static const Api a=[]{
        auto h=LoadLibraryExW(L"blood_m193.dll",nullptr,LOAD_LIBRARY_SEARCH_APPLICATION_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);
        if(!h)return Api{};
        Api x{reinterpret_cast<Fn>(GetProcAddress(h,"mf_mistral_kv_owner_v1")),
            reinterpret_cast<uint32_t(*)()>(GetProcAddress(h,"mf_mistral_kv_owner_v1_abi")),
            reinterpret_cast<int32_t(*)()>(GetProcAddress(h,"blood_thread_enter")),
            reinterpret_cast<void(*)()>(GetProcAddress(h,"blood_thread_leave")),
            reinterpret_cast<int32_t(*)()>(GetProcAddress(h,"blood_last_trap_code")),
            reinterpret_cast<int32_t(*)()>(GetProcAddress(h,"blood_cdylib_last_trap"))};
        if(!x.fn||!x.version||!x.enter||!x.leave||!x.trap||!x.cdtrap){FreeLibrary(h);return Api{};}
        return x;
    }();return a;
}
// Keep SEH outside C++ unwind scopes and pair every successful thread enter.
static bool enter(const Api& a){
    __try{return a.version()==kVersion&&a.enter()==0;}__except(EXCEPTION_EXECUTE_HANDLER){return false;}
}
static bool leave(const Api& a){
    __try{a.leave();return true;}__except(EXCEPTION_EXECUTE_HANDLER){return false;}
}
static bool invoke(const Api& a,const Input& in,Output& out,uint8_t* err,size_t n){
    __try {
        if(a.trap()||a.cdtrap())return false;
        const auto rc=a.fn(reinterpret_cast<const uint8_t*>(in.data()),sizeof(in),reinterpret_cast<uint8_t*>(out.data()),sizeof(out),err,n);
        return rc==0&&!a.trap()&&!a.cdtrap();
    }__except(EXCEPTION_EXECUTE_HANDLER){return false;}
}
#endif
bool blood(const Input& in,const Output& expected,Output& out){
#if defined(_WIN32) && defined(BLOOD_MF_MISTRAL_KV_OWNER) && BLOOD_MF_MISTRAL_KV_OWNER
    auto& a=api();if(!a.fn||!enter(a))return false;
    struct Cleanup{const Api& a;bool done=false;~Cleanup(){if(!done)leave(a);}} cleanup{a};
    std::array<uint8_t,512> err{};
    for(size_t i=0;i<out.size();++i)out[i]=~expected[i];
    bool ok=false;
    try{ok=invoke(a,in,out,err.data(),err.size())&&out==expected;}catch(...){}
    cleanup.done=true;
    if(!leave(a)||!ok)return false;
    ++count;return true;
#else
    (void)in;(void)expected;(void)out;return false;
#endif
}
}
