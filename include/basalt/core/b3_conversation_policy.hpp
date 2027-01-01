#pragma once
#include <array>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
namespace basalt::core::b3conv {
constexpr size_t limit=64, data=12;
constexpr uint64_t version=2,marker=36503;
enum class Mode:uint64_t {CanFit,Holds,Pressure,Admission,Covers,Supersedes};
enum class Status {Ok,Disabled,Unsupported,DllFail,ThreadFail,Trap,BloodErr,BadPlan,Exc};
using Input=std::array<uint64_t,data+2*limit>;
using Output=std::array<uint64_t,5>;
struct Plan{uint64_t value=0,aux=0;};
inline Input request(Mode mode,std::initializer_list<uint64_t> args){
    Input in{};in[0]=version;in[1]=(uint64_t)mode;
    if(args.size()>data-2){in[0]=0;return in;}
    std::copy(args.begin(),args.end(),in.begin()+2);return in;
}
inline bool stock(const Input& x,Output& out){
    out={};if(x[0]!=version||x[1]>5)return false;
    uint64_t value=0,aux=0;size_t end=0,n=0,m=0;
    switch((Mode)x[1]){
    case Mode::CanFit:
        end=10;if(x[2]>1)return false;
        value=x[2]&&x[4]<=x[3]&&x[5]<=x[3]-x[4]&&x[6]<x[7]&&
              x[8]<=x[3]-x[4]-x[5]&&x[9]<=x[3]-x[4]-x[5]-x[8];break;
    case Mode::Holds:{
        end=8;if(x[2]>1)return false;
        const uint64_t extra=x[6]-std::min(x[6],x[7]);
        aux=extra>UINT64_MAX-x[4]?UINT64_MAX:x[4]+extra;
        value=x[2]&&aux<=x[3]&&x[5]<=x[3]-aux;break;}
    case Mode::Pressure:
        end=6;value=x[2]>x[3]?1:x[4]>=x[5]?2:0;break;
    case Mode::Admission:
        end=7;if(x[2]>1||x[3]>1)return false;
        value=!x[2]?1:!x[3]?2:(x[4]<x[6]||x[5]>x[4]-x[6])?3:0;break;
    case Mode::Covers:{
        end=7;if(x[2]>1||x[3]>1||x[4]>1||x[5]>limit||x[6]>limit)return false;
        n=(size_t)x[5];m=(size_t)x[6];bool live=x[4]!=0,all=true;
        for(size_t i=0;i<n;++i){if(x[data+i]>1)return false;live|=x[data+i]!=0;}
        for(size_t i=0;i<m;++i){if(x[data+limit+i]>1)return false;all&=x[data+limit+i]!=0;}
        value=x[2]&&x[3]&&live&&all;break;}
    case Mode::Supersedes:{
        end=4;if(x[2]>1||x[3]>limit)return false;
        n=m=(size_t)x[3];size_t best=0;
        for(size_t i=0;i<n;++i){if(x[data+limit+i]>1)return false;if(x[data+i]>x[data+best])best=i;}
        value=x[2]&&n&&x[data+best]!=0&&x[data+limit+best];break;}
    }
    for(size_t i=end;i<data;++i)if(x[i])return false;
    for(size_t i=n;i<limit;++i)if(x[data+i])return false;
    for(size_t i=m;i<limit;++i)if(x[data+limit+i])return false;
    out={0,version,value,aux,marker};return true;
}
bool blood_enabled();
bool resolve(const Input&,Plan&);
Status last_status();
uint64_t calls();
}
