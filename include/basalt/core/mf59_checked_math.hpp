#pragma once
#include <cstdint>
namespace basalt::core::mf59::checked {
inline bool add(uint64_t a,uint64_t b,uint64_t& r){if (a>UINT64_MAX-b)return false;r=a+b;return true;}
inline bool mul(uint64_t a,uint64_t b,uint64_t& r){if (b && a>UINT64_MAX/b)return false;r=a*b;return true;}
inline bool stride(uint64_t unit,uint64_t blob,uint64_t& r){
    if(!unit)return false;
    const auto remainder=blob%unit;
    if(!remainder){r=blob;return true;}
    return add(blob,unit-remainder,r);
}
inline bool fixed(uint64_t stage,uint64_t ptrs,uint64_t stages,uint64_t experts,uint64_t& r){
    uint64_t bounds,tmp;
    return add(experts,1,bounds)&&mul(bounds,4,bounds)&&add(stage,512,tmp)&&
           add(tmp,bounds,tmp)&&add(tmp,ptrs,tmp)&&mul(stages,tmp,r);
}
inline bool rows(uint64_t tokens,uint64_t used,uint64_t embd,uint64_t& r){
    uint64_t pairs;return mul(tokens,used,pairs)&&mul(pairs,embd,r);
}
}
