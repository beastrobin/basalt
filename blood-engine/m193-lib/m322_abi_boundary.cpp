// CPU checked M322 v2 ABI boundaries and first-use concurrency.
#include "basalt/core/m322_blood_filedreads_consumer.hpp"
#include <windows.h>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
using namespace basalt::core::m322;
int main(){
    _putenv_s("BLOOD_M322_FILEREADS_CONSUMER","1");
    std::atomic<int> bad{0};std::vector<std::thread> th;
    for(int i=0;i<8;i++)th.emplace_back([&]{
        for(int j=0;j<128;j++){
            const uint64_t st[3]={1,2,UINT64_MAX},rd[3]={1,1,UINT64_MAX};
            ConsumerMarkPlan p;
            if(!filereads_consumer_plan(3,st,rd,p)||p.count!=1||p.ready_mask!=1||
               !p.failed||p.processed!=2||p.first_pending_entry!=kNone)++bad;
        }
    });
    for(auto& t:th)t.join();auto concurrent=m322_calls();if(concurrent!=1024)++bad;
    ConsumerMarkPlan p;
    const uint64_t invalid[1]={UINT64_MAX},yes[1]={1},no[1]={0},ready[1]={1};
    auto reject=[&](bool ok){if(ok||p.ok||last_status()!=Status::Unsupported)++bad;};
    reject(filereads_consumer_plan(65,nullptr,nullptr,p));
    reject(filereads_consumer_plan(1,nullptr,yes,p));
    reject(filereads_consumer_plan(1,ready,nullptr,p));
    reject(filereads_consumer_plan(1,invalid,yes,p));
    reject(filereads_consumer_plan(1,ready,invalid,p));
    if(!filereads_consumer_plan(1,invalid,no,p)||p.count||p.processed!=1||p.ready_mask)++bad;
    if(!filereads_consumer_plan(0,nullptr,nullptr,p)||p.processed||p.count||p.first_pending_entry!=kNone)++bad;
    std::array<uint64_t,64> st{},rd{};
    st[63]=1;rd[63]=1;
    if(!filereads_consumer_plan(64,st.data(),rd.data(),p)||p.ready_mask!=(uint64_t{1}<<63)||p.count!=1||p.processed!=64)++bad;
    auto h=GetModuleHandleW(L"blood_m193.dll");
    if(!h)return 2;
    using Fn=uint64_t(*)(uint8_t*,size_t,uint8_t*,size_t,uint8_t*,size_t);
    auto f=reinterpret_cast<Fn>(GetProcAddress(h,"m322_filedreads_consumer_plan_v2"));
    auto enter=reinterpret_cast<int32_t(*)()>(GetProcAddress(h,"blood_thread_enter"));
    auto leave=reinterpret_cast<void(*)()>(GetProcAddress(h,"blood_thread_leave"));
    if(!f||!enter||!leave||enter()!=0)return 2;
    std::array<uint64_t,7> in{3,1,1,2,1,UINT64_MAX,UINT64_MAX};
    std::array<uint64_t,7> out{};std::array<uint8_t,64> err{};
    auto raw=[&](size_t ni,size_t no){return f(reinterpret_cast<uint8_t*>(in.data()),ni,
        reinterpret_cast<uint8_t*>(out.data()),no,err.data(),err.size());};
    if(!raw(7,56)||!raw(56,55)||!raw(55,56)||!raw(0,56)||!raw(56,0))++bad;
    in[0]=65;if(!raw(56,56))++bad;in[0]=3;
    in[1]=3;if(!raw(56,56))++bad;in[1]=1;
    in[2]=2;if(!raw(56,56))++bad;in[2]=1;
    // Post-failure suffix has malformed flags and state, deliberately
    // unobserved. Inactive poison state is also ignored.
    if(raw(56,56)||out[1]!=1||out[3]!=1||out[4]!=2||out[5]!=1||out[6]!=32212)++bad;
    in={1,UINT64_MAX,0,0,0,0,0};
    if(raw(24,56)||out[1]!=0||out[4]!=1||out[5]!=0||out[6]!=32212)++bad;
    leave();
    auto before=m322_calls();if(before!=concurrent+3)++bad;
    _putenv_s("BLOOD_M322_FILEREADS_CONSUMER","0");
    if(filereads_consumer_plan(1,ready,yes,p)||p.ok||last_status()!=Status::Disabled||m322_calls()!=before)++bad;
    std::printf("M322_ABI parallel=%llu host_rejects=5 raw_rejects=8 inactive/suffix/mask valid disabled bad=%d\n",
                (unsigned long long)concurrent,bad.load());
    return bad!=0;
}
