#pragma once
// Shared checked host boundary for the versioned tokenizer planning exports.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <array>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif
namespace basalt::core::tokenizer_blood {
enum class Status { Ok, Disabled, Unsupported, DllFail, ThreadFail, Trap, BloodErr, BadPlan, Exc };
inline bool add(size_t a,size_t b,size_t& n){
    if(b>std::numeric_limits<size_t>::max()-a)return false;
    n=a+b;return true;
}
inline bool mul(size_t a,size_t b,size_t& n){
    if(a&&b>std::numeric_limits<size_t>::max()/a)return false;
    n=a*b;return true;
}
inline void wr(uint8_t* b,size_t off,uint64_t v){std::memcpy(b+off,&v,8);}
inline uint64_t rd(const uint8_t* b,size_t off){uint64_t v=0;std::memcpy(&v,b+off,8);return v;}
#ifdef _WIN32
using Fn=uint64_t(*)(const uint8_t*,size_t,uint8_t*,size_t,uint8_t*,size_t);
struct Api{Fn run{};int32_t(*enter)(){};void(*leave)(){};int32_t(*trap)(){};};
inline Api load(const char* name) noexcept {
    HMODULE h=LoadLibraryExW(L"blood_m193.dll",nullptr,LOAD_LIBRARY_SEARCH_APPLICATION_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);
    if(!h)return {};
    Api a{reinterpret_cast<Fn>(GetProcAddress(h,name)),
          reinterpret_cast<int32_t(*)()>(GetProcAddress(h,"blood_thread_enter")),
          reinterpret_cast<void(*)()>(GetProcAddress(h,"blood_thread_leave")),
          reinterpret_cast<int32_t(*)()>(GetProcAddress(h,"blood_last_trap_code"))};
    if(!a.run||!a.enter||!a.leave||!a.trap){FreeLibrary(h);return {};}
    return a;
}
inline uint64_t raw(Fn f,const uint8_t* in,size_t ni,uint8_t* out,size_t no,uint8_t* err,size_t ne,bool& trap){
    __try{return f(in,ni,out,no,err,ne);}
    __except(EXCEPTION_EXECUTE_HANDLER){trap=true;return 1;}
}
inline Status invoke(const Api& a,const uint8_t* in,size_t ni,uint8_t* out,size_t no){
    if(!a.run)return Status::DllFail;
    if(a.enter()!=0)return Status::ThreadFail;
    struct Exit {const Api& a;~Exit(){a.leave();}} exit{a};
    std::array<uint8_t,512> err{};
    bool trap=false;uint64_t rc=1;
    try{rc=raw(a.run,in,ni,out,no,err.data(),err.size(),trap);}
    catch(...){return Status::Exc;}
    if(trap||a.trap()!=0)return Status::Trap;
    if(rc!=0)return rc==2?Status::Unsupported:Status::BloodErr;
    return Status::Ok;
}
#endif
}
