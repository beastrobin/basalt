// M315 v2: actual direct SSD lookup ordering and live staging decision. Native owner retains
// oldest_slot (including prompt hits), duplicate pending ownership, overflow/break, IO and CUDA.
#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <climits>
namespace basalt::core::m315 {
constexpr uint64_t version=2, marker=31503;
constexpr size_t max_order=512,order_data=6;
enum class Status {Ok,Disabled,Unsupported,DllFail,ThreadFail,Trap,BloodErr,BadPlan,Exc};
using OrderInput=std::array<uint64_t,order_data+3*max_order>;
using OrderOutput=std::array<uint64_t,4+max_order>;
using StageInput=std::array<uint64_t,18>;
using StageOutput=std::array<uint64_t,10>;
struct StagePlan{uint64_t ss=0,next=0,skip=0,span=0,padded=0,fits=0,admit=0;bool blood=false;};
inline bool order_stock(const OrderInput& x,OrderOutput& out){
    out={};
    if(x[0]!=version||x[1]>max_order||x[2]>max_order||x[1]>x[2]||x[3]>1||x[4]>1||x[5])return false;
    const size_t n=size_t(x[1]);
    std::array<bool,max_order> seen{};
    std::array<size_t,max_order> work{};
    for(size_t i=0;i<n;++i){
        const auto idx=x[order_data+3*i],rows=x[order_data+3*i+1],gpu=x[order_data+3*i+2];
        if(idx>=x[2]||seen[size_t(idx)]||rows>INT_MAX||gpu>1)return false;
        seen[size_t(idx)]=true;work[i]=i;
    }
    for(size_t i=order_data+3*n;i<x.size();++i)if(x[i])return false;
    if(x[3])std::stable_sort(work.begin(),work.begin()+n,[&](size_t a,size_t b){
        return x[order_data+3*a+1]>x[order_data+3*b+1];});
    if(x[4])std::stable_partition(work.begin(),work.begin()+n,[&](size_t i){return x[order_data+3*i+2]!=0;});
    out[1]=version;out[2]=marker;out[3]=n;
    for(size_t i=0;i<n;++i)out[4+i]=x[order_data+3*work[i]];
    return true;
}
inline bool stage_stock(const StageInput& x,StageOutput& out){
    out={};
    const auto head=x[1],cap=x[2],align=x[3],off=x[4],bytes=x[5],range_off=x[6],range_bytes=x[7],stride=x[8];
    const auto no=x[9],uses=x[10],again=x[11],margin=x[12],look=x[13],oldlook=x[14],old=x[15],byuse=x[16];
    if(x[0]!=version||!cap||cap>max_order||head>=cap||!align||!bytes||!stride||
       off<range_off||range_bytes>UINT64_MAX-range_off||no>1||uses>1||again>1||margin>INT_MAX||look>UINT16_MAX||oldlook>UINT16_MAX||
       old>1||byuse>1||x[17]||(no&&old)||(!old&&oldlook))return false;
    const auto rel=off-range_off;
    if(rel>range_bytes||bytes>range_bytes-rel)return false;
    const auto skip=off%align;
    if(bytes>UINT64_MAX-skip)return false;
    const auto span=skip+bytes, units=span/align+uint64_t(span%align!=0);
    if(units>UINT64_MAX/align)return false;
    const auto padded=units*align;
    const bool fits=padded-skip<=range_bytes-rel;
    if((fits?padded:span)>stride)return false;
    const bool admit=!(no||(uses&&!again)||(old&&margin>0&&byuse&&look<oldlook+margin));
    out={0,version,marker,head,(head+1)%cap,skip,span,padded,uint64_t(fits),uint64_t(admit)};
    return true;
}
bool blood_enabled();
bool resolve_order(const OrderInput&,OrderOutput&);
bool resolve_stage(const StageInput&,StageOutput&);
Status last_status();
uint64_t m315_calls();
void note_consumed();
template<class Rows,class Gpu> bool order_consumed(int* order,int n,int k,bool sort,bool partition,Rows rows,Gpu gpu){
#if defined(BLOOD_M315_DIRECT_LOAD) && BLOOD_M315_DIRECT_LOAD
    if(!blood_enabled()||!order||n<2||(!sort&&!partition)||k<0||n>k||size_t(k)>max_order)return false;
    OrderInput in{};in[0]=version;in[1]=uint64_t(n);in[2]=uint64_t(k);in[3]=sort;in[4]=partition;
    for(int i=0;i<n;++i){
        const int idx=order[i];if(idx<0||idx>=k)return false;
        const int64_t nr=rows(idx);if(nr<0||nr>INT_MAX)return false;
        in[order_data+3*i]=uint64_t(idx);in[order_data+3*i+1]=uint64_t(nr);in[order_data+3*i+2]=uint64_t(gpu(idx));
    }
    OrderOutput out{};
    if(!resolve_order(in,out))return false;
    for(int i=0;i<n;++i)order[i]=int(out[4+i]); // exact validated permutation of actual original indices
    note_consumed();return true;
#else
    (void)order;(void)n;(void)k;(void)sort;(void)partition;(void)rows;(void)gpu;return false;
#endif
}
inline bool choose_stage(const StageInput& in,StagePlan& p){
    p={};StageOutput out{};
    if(!stage_stock(in,out))return false;
    bool used=false;
#if defined(BLOOD_M315_DIRECT_LOAD) && BLOOD_M315_DIRECT_LOAD
    if(blood_enabled()){StageOutput candidate{};if(resolve_stage(in,candidate)){out=candidate;used=true;}}
#endif
    p={out[3],out[4],out[5],out[6],out[7],out[8],out[9],used};return true;
}
inline void stage_consumed(StagePlan& p){
#if defined(BLOOD_M315_DIRECT_LOAD) && BLOOD_M315_DIRECT_LOAD
    if(p.blood){p.blood=false;note_consumed();}
#else
    (void)p;
#endif
}
}
