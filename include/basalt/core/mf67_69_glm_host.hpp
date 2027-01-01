#pragma once
#include <array>
#include <cstdint>
#include <algorithm>
#include <limits>
namespace basalt::core::mf67_69 {
enum class Op:uint64_t { Equal, Kind, Less, AtMost, Dsa, Product, Projection, HeadBytes, SharedWidth, Dispatch, VocabBytes, MaskBytes, Save, Restore, KvCount, Positive, Q8Row };
using Input=std::array<uint64_t,6>;
using Output=std::array<uint64_t,5>;
constexpr uint64_t imax=INT32_MAX, lmax=INT64_MAX, umax=UINT64_MAX;
inline bool mul(uint64_t a,uint64_t b,uint64_t& v){if(b&&a>umax/b)return false;v=a*b;return true;}
inline bool add(uint64_t a,uint64_t b,uint64_t& v){if(a>umax-b)return false;v=a+b;return true;}
inline bool stock(const Input& x,Output& y){
    y={2,676903,0,0,0};
    if(x[0]!=2||x[1]>uint64_t(Op::Q8Row))return false;
    const auto a=x[2],b=x[3],c=x[4],d=x[5];auto& v=y[2];auto& w=y[3];auto& z=y[4];
    switch(Op(x[1])){
    case Op::Equal: if(c||d)return false;v=a==b;break;
    case Op::Kind: if(b||c||d)return false;v=a<=1;break;
    case Op::Less: if(c||d)return false;v=a<b;break;
    case Op::AtMost: if(c||d)return false;v=a<=b;break;
    case Op::Dsa: { // pos, T, KP, top: the cell IDs and all downstream counts use int32.
        uint64_t end=0;
        if(a>imax||!b||b>imax||!c||c>imax||d>imax||!add(a,b,end)||end>imax)return false;
        w=end/c;v=w-a/c;z=w?std::max<uint64_t>(1,std::min(w,d/c)):0;
        if(z+1>imax/c)return false;
        break;}
    case Op::Product: if(c||d||!mul(a,b,v))return false;break;
    case Op::Projection: v=a==b&&c==d;break;
    case Op::HeadBytes: if(!b||b>imax||c||d)return false;v=a/b;break;
    case Op::SharedWidth: if(a>imax||b>imax||c||d||!mul(a,b,v)||v>imax)return false;break;
    case Op::Dispatch: if(a>imax||b>imax||c>imax||d)return false;v=a<b;w=a==c?0:a;break;
    case Op::VocabBytes: if(!a||a>imax||b||c||d||!mul(a,4,v))return false;break;
    case Op::MaskBytes: if(!a||a>imax||b||c||d)return false;v=(a/32+(a%32!=0))*4;break;
    case Op::Save: if(d)return false;v=a<=lmax&&c<=lmax&&a<=b&&a<=c;break;
    case Op::Restore: if(c||d)return false;v=a<=lmax&&a<=b;break;
    case Op::KvCount: if(b>imax||c>imax||d||!add(b,c,w)||w>imax)return false;v=a==w;break;
    case Op::Positive: if(c||d)return false;v=a>0&&a<=imax&&b>0&&b<=imax;break;
    case Op::Q8Row: if(!a||a>imax||a%32||b||c||d||!mul(a/32,34,v))return false;break;
    }
    return true;
}
bool enabled();
bool blood(const Input&,const Output&,Output&);
uint64_t calls();
inline bool plan(Op op,Output& out,uint64_t a,uint64_t b=0,uint64_t c=0,uint64_t d=0){
    const Input in{2,uint64_t(op),a,b,c,d};
    Output expected{};
    if(!stock(in,expected))return false;
    if(enabled()&&blood(in,expected,out))return true;
    out=expected;return true;
}
inline bool predicate(Op op,uint64_t a,uint64_t b=0,uint64_t c=0,uint64_t d=0){
    Output o{};return plan(op,o,a,b,c,d)&&o[2]==1;
}
inline bool scalar(Op op,uint64_t& value,uint64_t a,uint64_t b=0){
    Output o{};if(!plan(op,o,a,b))return false;value=o[2];return true;
}
}
