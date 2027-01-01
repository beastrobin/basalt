// Only private CPU fixture access. Actual production methods extracted verbatim at build time.
#include "basalt/core/model_file.hpp"
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#include <windows.h>
#define private public
#include "basalt/core/expert_cache.hpp"
#undef private
#include "basalt/core/m312_blood_expert_cache_admit.hpp"
#include "m312_actual.inc"
namespace basalt::core {
ExpertCache::~ExpertCache() {} // CPU fixture never owns a device or backing allocation.
}
using basalt::core::ExpertCache;
namespace m=basalt::core::m312;
static int checks=0;
void ck(bool b){++checks;if(!b){printf("FAIL %d status=%d calls=%llu\n",checks,int(m::last_status()),(unsigned long long)m::calls());fflush(stdout);std::abort();}}
void gate(bool b){_putenv_s("BLOOD_M312_EXPERT_CACHE_ADMIT",b?"1":"0");}
void init(ExpertCache& c,int64_t full,int64_t nl,int64_t ne,bool per){
    c.slots_=full;c.live_slots_=full;c.n_layers_=nl;c.n_expert_=ne;c.per_layer_=per;
    c.next_free_=0;c.admitted_=0;c.residency_.assign(size_t(nl*ne),-1);
    if(per){c.layer_next_.resize(size_t(nl));for(int64_t l=0;l<nl;++l){int64_t a,b;c.layer_slot_range(l,a,b);c.layer_next_[size_t(l)]=int32_t(a);}}
}
void state(const ExpertCache& a,const ExpertCache& b){
    ck(a.live_slots_==b.live_slots_&&a.next_free_==b.next_free_&&a.admitted_==b.admitted_&&
       a.layer_next_==b.layer_next_&&a.residency_==b.residency_&&a.resident()==b.resident());
}
void scenario(bool per,int64_t slots,int nl,int ne){
    ExpertCache a,b;gate(false);init(a,slots,nl,ne,per);gate(true);init(b,slots,nl,ne,per);state(a,b);
    for(int64_t l=-1;l<=nl;++l){int64_t x,y,z,w;gate(false);a.layer_slot_range(l,x,y);gate(true);b.layer_slot_range(l,z,w);ck(x==z&&y==w);}
    // Fill in admission order without eviction, repeated hits and full refusal.
    for(int l=0;l<nl;++l)for(int e=0;e<ne;++e){
        gate(false);auto x=a.admit(l,e);gate(true);auto y=b.admit(l,e);ck(x==y);state(a,b);
        gate(false);x=a.admit(l,e);gate(true);y=b.admit(l,e);ck(x==y);state(a,b);
    }
    std::mt19937_64 rng(888+slots+per);
    for(int i=0;i<300;++i){
        int64_t l=int64_t(rng()%(nl+2))-1,e=int64_t(rng()%(ne+2))-1,t=int64_t(rng()%(slots+2))-1;
        int op=int(rng()%5);if(op==0){
            gate(false);auto x=a.admit(l,e);gate(true);auto y=b.admit(l,e);ck(x==y);
        }else if(op==1){
            gate(false);auto x=a.restore(l,e,int32_t(t));gate(true);auto y=b.restore(l,e,int32_t(t));ck(x==y);
        }else if(op==2){
            gate(false);a.retire_to(std::max<int64_t>(0,t));gate(true);b.retire_to(std::max<int64_t>(0,t));
        }else if(op==3){
            // Model the already-observed actual mapped prefix after grow, not a device operation.
            a.live_slots_=b.live_slots_=std::max<int64_t>(0,t);
        }else{
            gate(false);auto x=a.slot_of(l,e);gate(true);auto y=b.slot_of(l,e);ck(x==y);
        }
        state(a,b);
    }
    if(per){a.layer_next_.clear();b.layer_next_.clear();gate(false);a.retire_to(0);gate(true);b.retire_to(0);
        gate(false);a.live_slots_=slots;auto x=a.admit(0,0);gate(true);b.live_slots_=slots;auto y=b.admit(0,0);ck(x==y);state(a,b);
        a.layer_next_.assign(size_t(nl),-1);b.layer_next_=a.layer_next_;
        gate(false);x=a.admit(0,0);gate(true);y=b.admit(0,0);ck(x==y);state(a,b);}
    // Partial actual unmap result is a prefix observed by caller, not the requested target.
    gate(false);init(a,slots,nl,ne,per);gate(true);init(b,slots,nl,ne,per);
    for(int i=0;i<std::min<int64_t>(slots,nl*ne);++i){
        gate(false);ck(a.restore(i/ne,i%ne,i));gate(true);ck(b.restore(i/ne,i%ne,i));
    }
    gate(false);a.retire_to(slots/2);gate(true);b.retire_to(slots/2);state(a,b);
    // clear same count even with stock's distinct arrival-order admitted_ accounting.
    for(int i=0;i<nl*ne;++i)if(b.residency_[i]>=0)ck(b.residency_[i]<b.live_slots_);
}
void raw(){
    auto h=GetModuleHandleW(L"blood_m193.dll");ck(h!=nullptr);
    using Fn=uint64_t(*)(uint8_t*,size_t,uint8_t*,size_t,uint8_t*,size_t);
    auto f=reinterpret_cast<Fn>(GetProcAddress(h,"m312_expert_cache_admit_plan_v3"));
    auto abi=reinterpret_cast<uint32_t(*)()>(GetProcAddress(h,"m312_expert_cache_admit_plan_v3_abi"));
    auto enter=reinterpret_cast<int32_t(*)()>(GetProcAddress(h,"blood_thread_enter"));
    auto leave=reinterpret_cast<void(*)()>(GetProcAddress(h,"blood_thread_leave"));
    ck(f&&abi&&enter&&leave&&enter()==0&&abi()==3);
    auto in=m::request(m::Mode::Admit,{10,7,3,2,1,6,m::none,0,3});
    m::Output out{},expected{};std::array<uint8_t,64> err{};
    auto call=[&](size_t ni,size_t no){return f(reinterpret_cast<uint8_t*>(in.data()),ni,reinterpret_cast<uint8_t*>(out.data()),no,err.data(),err.size());};
    ck(m::stock(in,expected)&&call(sizeof(in),sizeof(out))==0&&out==expected);
    ck(call(8,sizeof(out))!=0);ck(call(sizeof(in)-1,sizeof(out))!=0);ck(call(sizeof(in),sizeof(out)-1)!=0);
    auto saved=in;
    for(auto [i,v]:std::vector<std::pair<size_t,uint64_t>>{{0,2},{1,4},{2,UINT64_MAX},{3,11},{4,0},{5,3},{6,2},{7,11},{8,10},{9,11},{10,UINT64_MAX},{11,1},{12,1}}){
        in=saved;in[i]=v;ck(call(sizeof(in),sizeof(out))!=0);ck(!m::stock(in,expected));}
    in=m::request(m::Mode::Retire,{3,2,64});
    for(size_t i=0;i<64;++i)in[m::in_data+i]=i%3?i:m::none;
    ck(m::stock(in,expected)&&call(sizeof(in),sizeof(out))==0&&out==expected);
    in[4]=65;ck(call(sizeof(in),sizeof(out))!=0);in[4]=64;in[16]=UINT64_MAX-1;ck(call(sizeof(in),sizeof(out))!=0);
    leave();
}
int main(int argc,char**argv){
    const std::string mode=argc>1?argv[1]:"real";
    for(bool per:{false,true})for(auto n:{1,2,7,73,111})scenario(per,n,3,37);
    auto calls=m::calls();
    if(mode=="real"){ck(calls>0);raw();}
    else if(mode=="partial"){ck(calls>0);}
    else ck(calls==0);
    // Independent callers' first-use and per-thread registration. Stable gate, no env mutation in threads.
    if(mode=="real"){
        gate(true);std::atomic<int> bad{0};
        std::array<std::thread,8> ts;
        for(auto& t:ts)t=std::thread([&]{for(int i=0;i<100;++i){
            m::Plan p;if(!m::resolve(m::request(m::Mode::Range,{10,3,2}),p)||p.result!=6||p.next!=10)++bad;}});
        for(auto& t:ts)t.join();ck(bad==0);
    }
    printf("M312 v3 actual extracted host methods %s PASS %d checks calls=%llu\n",mode.c_str(),checks,(unsigned long long)m::calls());
}
