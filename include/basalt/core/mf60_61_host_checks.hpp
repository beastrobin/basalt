#pragma once
// Checked host-only primitives for the ERNIE55 session and DSpark consumers.
#include <cstdint>
#include <cstddef>
#include <climits>
#include <algorithm>
#include <vector>
namespace basalt::core::mf6061 {
inline bool mul(uint64_t a,uint64_t b,uint64_t& o) {
    if(b && a>UINT64_MAX/b)return false;
    o=a*b;return true;
}
inline bool add(uint64_t a,uint64_t b,uint64_t& o) {
    if(a>UINT64_MAX-b)return false;
    o=a+b;return true;
}
inline bool history_cap(uint64_t elems,uint64_t old,uint64_t& cap) {
    constexpr uint64_t limit=SIZE_MAX/sizeof(int32_t);
    if(elems>limit||old>limit)return false;
    if(elems<=old){cap=0;return true;}
    uint64_t doubled;
    if(!mul(old,2,doubled)||doubled>limit)return false;
    cap=std::max(elems,doubled);return true;
}
inline bool handoff_bytes(uint64_t rows,uint64_t hc,uint64_t emb,uint64_t& bytes) {
    return mul(rows,hc,bytes)&&mul(bytes,emb,bytes)&&mul(bytes,sizeof(float),bytes)&&bytes<=SIZE_MAX;
}
inline bool feature_floats(uint64_t layers,uint64_t emb,uint64_t& floats) {
    return mul(layers,emb,floats)&&floats<=INT_MAX;
}
inline bool weight_bytes(uint64_t dense,uint64_t stages,uint64_t cap,uint64_t blob,uint64_t scratch,uint64_t& bytes) {
    return mul(stages,cap,bytes)&&mul(bytes,blob,bytes)&&add(dense,bytes,bytes)&&add(bytes,scratch,bytes);
}
inline bool host_bytes(uint64_t w1,uint64_t experts,uint64_t& bytes) {
    return mul(w1,2,bytes)&&add(bytes,experts,bytes);
}
inline int feature_slot(const std::vector<int>& layers,int layer) {
    for(size_t i=0;i<layers.size()&&i<=INT_MAX;++i)if(layers[i]==layer)return int(i);
    return -1;
}
inline int64_t flush_count(int64_t upto,int64_t start,int64_t count) {
    if(count<=0||upto<=start)return 0;
    // Signed order proved positive; unsigned subtraction exactly represents the
    // mathematical distance even across INT64_MIN..INT64_MAX.
    return int64_t(std::min(uint64_t(upto)-uint64_t(start),uint64_t(count)));
}
}
