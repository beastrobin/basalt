#pragma once
#include <array>
#include <cstdint>
#include <cstddef>
#include <limits>

namespace basalt::core::glm_forward_state {
static_assert(sizeof(size_t)==8 && sizeof(float)==4 && sizeof(int32_t)==4);
constexpr uint64_t version=1, marker=73201, nil=UINT64_MAX, imax=INT32_MAX, lmax=INT64_MAX;
enum class Phase:uint64_t { Settle, Window, Checkpoint, Restore };
enum class Act:uint64_t { Ready, Back, Reject, Skip, Regions, Restore };
using Input=std::array<uint64_t,12>;
using Output=std::array<uint64_t,10>;
inline uint64_t word(int64_t p){return uint64_t(p);}
inline int64_t position(uint64_t p){return p==nil?-1:int64_t(p);}
inline bool pos_or_nil(uint64_t p){return p==nil||p<=lmax;}
inline uint64_t act(const Output& o){return o[2];}
inline Input input(Phase p,uint64_t a=0,uint64_t b=0,uint64_t c=0,uint64_t d=0,uint64_t e=0,
                   uint64_t f=0,uint64_t g=0,uint64_t h=0,uint64_t i=0,uint64_t j=0){
    return {version,uint64_t(p),a,b,c,d,e,f,g,h,i,j};
}
// Exact stock transition for legal owner snapshots; malformed extents fail
// before a device copy, region publication, or signed arithmetic.
inline bool stock(const Input& x,Output& y){
    if(x[0]!=version||x[1]>uint64_t(Phase::Restore))return false;
    const auto a=x[2],b=x[3],c=x[4],d=x[5],e=x[6],f=x[7],g=x[8],h=x[9],i=x[10],j=x[11];
    y={version,marker,0,0,0,0,0,0,0,0};
    auto set=[&](Act v){y[2]=uint64_t(v);};
    switch(Phase(x[1])){
    case Phase::Settle: // pos, end, first-pos, has-first
        if(a>lmax||!pos_or_nil(b)||!pos_or_nil(c)||d>1||e||f||g||h||i||j)return false;
        y[3]=b;y[4]=c;
        if(a==b||(!a&&b==nil)){set(Act::Ready);return true;}
        if(d&&a&&a==c){set(Act::Back);y[3]=a;y[4]=nil;return true;}
        set(Act::Reject);return true;
    case Phase::Window: // pos, rows, end, first-pos, has-first, small-window cap, context
        if(a>imax||!b||b>imax||!pos_or_nil(c)||!pos_or_nil(d)||e>1||!f||f>imax||
           b>imax-a||a>g||b>g-a||h||i||j)return false;
        set(e&&a&&a!=c&&a==d?Act::Back:Act::Ready);
        y[3]=a+b;y[4]=e&&b>1&&b<=f?a+1:nil;return true;
    case Phase::Checkpoint: { // pos, save, drafts, keep, newest, nsel[0:2], E, stride
        if(b>1||c>1||j)return false;
        if(!c){set(Act::Skip);return true;}
        if(a>lmax||d>2||!pos_or_nil(e)||!h||h>imax||!i||i>imax||f>i||g>i||
           h>SIZE_MAX/(2*sizeof(float))||i>SIZE_MAX/(2*sizeof(int32_t)))return false;
        uint64_t row=0,selected=0;
        if(b&&a){
            const auto wanted=a-1;
            if(!d||e==nil||wanted>e||e-wanted>=d){set(Act::Reject);return true;}
            row=d-1-(e-wanted);selected=row?g:f;
        }
        set(Act::Regions);y[3]=selected;y[4]=row*h;y[5]=row*i;
        y[6]=h*sizeof(float);y[7]=i*sizeof(int32_t);return true;
    }
    case Phase::Restore: // pos, drafts, has-head, header-version, nsel, stride
        if(a>lmax||b>1||c>1||g||h||i||j)return false;
        if(b&&(!c||d!=1||e>imax||f>imax||e>f||(a?e==0:e!=0))){set(Act::Reject);return true;}
        set(Act::Restore);y[3]=a;y[4]=nil;y[5]=b&&a?1:0;y[6]=y[5]?a-1:nil;
        y[7]=b?e:0;y[8]=0;return true;
    }
    return false;
}
bool enabled();
bool blood(const Input&,const Output&,Output&);
uint64_t calls();
inline bool plan(const Input& i,Output& o){
    Output expected{};
    if(!stock(i,expected))return false;
    if(enabled()&&blood(i,expected,o))return true;
    o=expected;return true;
}
}
