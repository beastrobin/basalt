// CPU M320 exact ABI boolean domain, raw malformed lengths/flags and first use.
#include "basalt/core/m320_blood_loader_file_open.hpp"
#include <windows.h>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
using namespace basalt::core::m320;
bool exact(bool hf,bool ad,bool ca,bool dk,bool bk){
    OpenPlan p;
    if(!loader_file_open_plan(hf,ad,ca,dk,bk,p))return false;
    return p.ok&&p.code==0&&p.buffered_is_caller_fd==uint64_t(hf)&&p.owns_buffered==uint64_t(!hf)&&
           p.both_failed==uint64_t(!dk&&!bk)&&p.open_ok==uint64_t(dk||bk)&&
           p.all_direct_broken==uint64_t(!dk)&&p.cache_hit==uint64_t(ca)&&last_status()==Status::Ok;
}
int main(){
    _putenv_s("BLOOD_M320_LOADER_FILE_OPEN","1");
    std::atomic<int> bad{0};std::vector<std::thread> threads;
    for(int i=0;i<8;i++)threads.emplace_back([&]{
        for(int j=0;j<128;j++)if(!exact(true,true,j%2!=0,true,true))++bad;
    });
    for(auto& t:threads)t.join();
    const auto parallel=m320_calls();if(parallel!=1024)++bad;
    for(int b=0;b<32;b++)if(!exact(b&1,b&2,b&4,b&8,b&16))++bad;
    auto h=GetModuleHandleW(L"blood_m193.dll");
    using Fn=uint64_t(*)(uint8_t*,size_t,uint8_t*,size_t,uint8_t*,size_t);
    if(!h)return 2;
    auto f=reinterpret_cast<Fn>(GetProcAddress(h,"m320_loader_file_open_plan"));
    auto enter=reinterpret_cast<int32_t(*)()>(GetProcAddress(h,"blood_thread_enter"));
    auto leave=reinterpret_cast<void(*)()>(GetProcAddress(h,"blood_thread_leave"));
    if(!f||!enter||!leave||enter()!=0)return 2;
    std::array<uint64_t,5> in{1,1,0,1,1};std::array<uint64_t,8> out{};
    std::array<uint8_t,64> err{};
    auto raw=[&](size_t ni,size_t no){return f(reinterpret_cast<uint8_t*>(in.data()),ni,
        reinterpret_cast<uint8_t*>(out.data()),no,err.data(),err.size());};
    if(!raw(39,64)||!raw(40,63)||!raw(0,64)||!raw(40,0))++bad;
    for(size_t i=0;i<in.size();i++){auto old=in[i];in[i]=2;if(!raw(40,64))++bad;in[i]=old;}
    leave();
    const auto before=m320_calls();if(before!=parallel+32)++bad;
    OpenPlan p;
    _putenv_s("BLOOD_M320_LOADER_FILE_OPEN","0");
    if(loader_file_open_plan(true,true,true,true,true,p)||p.ok||last_status()!=Status::Disabled||m320_calls()!=before)++bad;
    std::printf("M320_ABI parallel=%llu bool_cases=32 raw_rejects=9 disabled bad=%d\n",(unsigned long long)parallel,bad.load());
    return bad!=0;
}
