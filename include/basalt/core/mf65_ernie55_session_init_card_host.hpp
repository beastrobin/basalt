#pragma once
// MF65 v2: checked host allocation/transfer plans. No CUDA or owner mutations.
#include "basalt/core/mf60_61_host_checks.hpp"
#include <array>
#include <initializer_list>
namespace basalt::core::mf65 {
constexpr uint64_t version=2,marker=65003;
enum class Mode:uint64_t { Hca,Dsa,Decode,Logits,Bias,Mask,Slice };
enum class Status { Ok,Disabled,Unsupported,DllFail,ThreadFail,Trap,BloodErr,BadPlan,Exc };
using Input=std::array<uint64_t,7>;
using Output=std::array<uint64_t,6>;
struct Plan{uint64_t first=0,second=0,third=0;bool blood=false;};
inline Input request(Mode mode,std::initializer_list<uint64_t> args){
    Input in{};in[0]=version;in[1]=uint64_t(mode);
    if(args.size()>5){in[0]=0;return in;}
    std::copy(args.begin(),args.end(),in.begin()+2);return in;
}
inline bool dim(uint64_t n){return n&&n<=INT_MAX;}
inline bool ctx(uint64_t n){return n&&n<=INT64_MAX;}
inline bool stock(const Input& x,Output& y){
    using mf6061::mul;using mf6061::add;
    y={};if(x[0]!=version||x[1]>6)return false;
    uint64_t a=x[2],b=x[3],c=x[4],d=x[5],e=x[6],p=0,q=0,z=0,tmp=0;
    size_t end=0;
    switch(Mode(x[1])){
    case Mode::Hca:
        end=7;
        if(!ctx(a)||!dim(b)||!dim(c)||!d||!dim(e)||
           !add(a/c,2,tmp)||tmp>INT64_MAX||!mul(b,d,p)||!mul(tmp,d,q)||
           !mul(c,e,z)||!mul(z,sizeof(float),z))return false;
        break;
    case Mode::Dsa:
        end=5;
        if(!ctx(a)||!b||!c||!mul(a,b,p)||!mul(a,c,q))return false;
        break;
    case Mode::Decode:
        end=4;
        // dec_entries+1 is an actual int expression, n_used<=32 is the model's supported geometry.
        if(!dim(a)||!dim(b)||b>32||!mul(a,b,p)||p>=INT_MAX)return false;
        break;
    case Mode::Logits:
        end=4;
        // Actual dalloc consumes element count, not bytes; verify byte extent and kernel int indexing.
        if(!dim(a)||!dim(b)||!mul(a,b,p)||p>INT_MAX||p>SIZE_MAX/sizeof(float))return false;
        break;
    case Mode::Bias:
        end=3;
        if(!dim(a)||!mul(a,sizeof(float),p))return false;
        break;
    case Mode::Mask:
        end=3;
        if(!dim(a)||!mul(a/32+(a%32!=0),sizeof(uint32_t),p))return false;
        break;
    case Mode::Slice:
        end=4;
        if(!b)return false;
        // No bytes+slice-1 overflow. Last offset < bytes, final step bounded.
        p=a/b+(a%b!=0);break;
    }
    for(size_t i=end;i<x.size();++i)if(x[i])return false;
    if(p>SIZE_MAX||q>SIZE_MAX||z>SIZE_MAX)return false;
    y={0,version,marker,p,q,z};return true;
}
bool blood_enabled();
bool resolve(const Input&,const Output&,Plan&);
Status last_status();
uint64_t calls();
void note_consumed();
inline void consume(Plan& p){
#if defined(BLOOD_MF65_ERNIE55_SESSION_INIT_CARD_HOST) && BLOOD_MF65_ERNIE55_SESSION_INIT_CARD_HOST
    if(p.blood){p.blood=false;note_consumed();}
#else
    (void)p;
#endif
}
// False means invalid dimensions, not a DLL failure. Legal stock plan always survives DLL failure.
inline bool plan(const Input& in,Plan& p){
    p={};Output expected{};
    if(!stock(in,expected))return false;
#if defined(BLOOD_MF65_ERNIE55_SESSION_INIT_CARD_HOST) && BLOOD_MF65_ERNIE55_SESSION_INIT_CARD_HOST
    if(blood_enabled()&&resolve(in,expected,p))return true;
#endif
    p={expected[3],expected[4],expected[5]};return true;
}
inline bool hca(int64_t context,int64_t win,int ratio,size_t row,int head,Plan& p){
    return plan(request(Mode::Hca,{uint64_t(context),uint64_t(win),uint64_t(ratio),row,uint64_t(head)}),p);
}
inline bool dsa(int64_t context,size_t kv,size_t idx,Plan& p){
    return plan(request(Mode::Dsa,{uint64_t(context),kv,idx}),p);
}
inline bool decode(int rows,int used,Plan& p){return plan(request(Mode::Decode,{uint64_t(rows),uint64_t(used)}),p);}
inline bool logits(int rows,int vocab,Plan& p){return plan(request(Mode::Logits,{uint64_t(rows),uint64_t(vocab)}),p);}
inline bool bias(int vocab,Plan& p){return plan(request(Mode::Bias,{uint64_t(vocab)}),p);}
inline bool mask(int vocab,Plan& p){return plan(request(Mode::Mask,{uint64_t(vocab)}),p);}
inline bool slices(size_t bytes,size_t slice,Plan& p){return plan(request(Mode::Slice,{bytes,slice}),p);}
}
