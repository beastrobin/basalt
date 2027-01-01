// MF43 checked v2 predicate bridge. No model/GPU calls.
#include "basalt/core/mf43_qwen35_block_drafter_meta.hpp"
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
using basalt::core::mf43::Mf43Status;
using Input=std::array<uint64_t,4>;
using Output=std::array<uint64_t,2>;
std::atomic<uint64_t> g_calls{0};
thread_local Mf43Status g_status=Mf43Status::Disabled;
#if defined(_WIN32) && defined(BLOOD_MF43_QWEN35_BLOCK_DRAFTER_META) && BLOOD_MF43_QWEN35_BLOCK_DRAFTER_META
using Fn=uint64_t(*)(const uint8_t*,size_t,uint8_t*,size_t,uint8_t*,size_t);
struct Api{Fn run{}; int32_t(*enter)(){}; void(*leave)(){}; int32_t(*trap)(){};};
const Api& load() noexcept {
    static const Api api=[]() noexcept -> Api {
        HMODULE h=LoadLibraryExW(L"blood_m193.dll",nullptr,
                                 LOAD_LIBRARY_SEARCH_APPLICATION_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);
        if(!h)return {};
        Api a{reinterpret_cast<Fn>(GetProcAddress(h,"mf43_qwen35_block_drafter_meta_v2")),
              reinterpret_cast<int32_t(*)()>(GetProcAddress(h,"blood_thread_enter")),
              reinterpret_cast<void(*)()>(GetProcAddress(h,"blood_thread_leave")),
              reinterpret_cast<int32_t(*)()>(GetProcAddress(h,"blood_last_trap_code"))};
        if(!a.run||!a.enter||!a.leave||!a.trap){FreeLibrary(h);return {};}
        return a;
    }();
    return api;
}
uint64_t call_raw(Fn f,const uint8_t* in,size_t in_n,uint8_t* out,size_t out_n,
                  uint8_t* err,size_t err_n,bool& native_trap) {
    __try {return f(in,in_n,out,out_n,err,err_n);}
    __except(EXCEPTION_EXECUTE_HANDLER){native_trap=true;return 1;}
}
#endif
uint64_t fail(Mf43Status s){g_status=s;return 0;}
uint64_t run(const Input& in){
    if(!basalt::core::mf43::blood_mf43_enabled())return fail(Mf43Status::Disabled);
#if defined(_WIN32) && defined(BLOOD_MF43_QWEN35_BLOCK_DRAFTER_META) && BLOOD_MF43_QWEN35_BLOCK_DRAFTER_META
    const auto& api=load();
    if(!api.run)return fail(Mf43Status::DllFail);
    if(api.enter()!=0)return fail(Mf43Status::ThreadFail);
    struct Exit{const Api& a;~Exit(){a.leave();}} exit{api};
    Output out{UINT64_MAX,0};
    std::array<uint8_t,512> err{};
    uint64_t rc=1; bool native_trap=false;
    try {
        rc=call_raw(api.run,reinterpret_cast<const uint8_t*>(in.data()),sizeof(in),
                    reinterpret_cast<uint8_t*>(out.data()),sizeof(out),err.data(),err.size(),native_trap);
    } catch(...){return fail(Mf43Status::Exc);}
    if(native_trap||api.trap()!=0)return fail(Mf43Status::Trap);
    if(rc!=0)return fail(rc==2?Mf43Status::Unsupported:Mf43Status::BloodErr);
    if(out[1]!=43002u)return fail(Mf43Status::Truncated);
    if(out[0]>1)return fail(Mf43Status::BadResult);
    g_status=Mf43Status::Ok;
    g_calls.fetch_add(1,std::memory_order_relaxed);
    return out[0];
#else
    (void)in;return fail(Mf43Status::DllFail);
#endif
}
} // namespace
namespace basalt::core::mf43 {
bool blood_mf43_enabled(){
#if defined(BLOOD_MF43_QWEN35_BLOCK_DRAFTER_META) && BLOOD_MF43_QWEN35_BLOCK_DRAFTER_META
    const char* e=std::getenv("BLOOD_MF43_QWEN35_BLOCK_DRAFTER_META");
    return e&&e[0]=='1'&&e[1]=='\0';
#else
    return false;
#endif
}
Mf43Status last_status(){return g_status;}
uint64_t call_count(){return g_calls.load(std::memory_order_relaxed);}
uint64_t blood_block_meta_targets_ok(uint64_t a,uint64_t b){return run({0,a,b,0});}
uint64_t blood_block_meta_conv_ok(int64_t a,int64_t b,int64_t c){return run({1,uint64_t(a),uint64_t(b),uint64_t(c)});}
uint64_t blood_block_meta_validate_block(int64_t a){return run({2,uint64_t(a),0,0});}
uint64_t blood_block_meta_validate_nblocks(int64_t a){return run({3,uint64_t(a),0,0});}
uint64_t blood_block_meta_validate_heads(int64_t a,int64_t b){return run({4,uint64_t(a),uint64_t(b),0});}
uint64_t blood_block_meta_validate_head_dim(int64_t a){return run({5,uint64_t(a),0,0});}
uint64_t blood_block_meta_validate_topk_rank_window(int64_t a,int64_t b,int64_t c){return run({6,uint64_t(a),uint64_t(b),uint64_t(c)});}
} // namespace basalt::core::mf43
