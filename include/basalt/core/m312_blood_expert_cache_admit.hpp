#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>

namespace basalt::core::m312 {
constexpr uint64_t version=3, marker=31203, none=UINT64_MAX, max_slot=INT32_MAX, max_count=INT64_MAX;
constexpr size_t chunk=64, in_data=12, out_data=8;
enum class Mode:uint64_t { Range, Admit, Restore, Retire };
enum class Status { Ok, Disabled, Unsupported, DllFail, ThreadFail, Trap, BloodErr, BadPlan, Exc };
using Input=std::array<uint64_t,in_data+chunk>;
using Output=std::array<uint64_t,out_data+chunk>;
struct Plan {
    uint64_t result=0,next=0,admitted=0,cursor=0,write=0;
    std::array<uint64_t,chunk> slots{};
};
inline uint64_t pack(int32_t x) { return x==-1?none:uint64_t(int64_t(x)); }
inline int32_t unpack(uint64_t x) { return x==none?-1:int32_t(x); }
inline Input request(Mode mode,std::initializer_list<uint64_t> args){
    Input in{};in[0]=version;in[1]=uint64_t(mode);
    if(args.size()>in_data-2){in[0]=0;return in;}
    std::copy(args.begin(),args.end(),in.begin()+2);return in;
}
inline bool slot(uint64_t s,uint64_t cap){return s==none||s<cap;}
inline bool stock(const Input& x,Output& y){
    y={};if(x[0]!=version||x[1]>3)return false;
    uint64_t result=0,next=0,admitted=0,cursor=0,write=0;
    size_t end=0,n=0;
    switch(Mode(x[1])){
    case Mode::Range:{
        end=5;const auto full=x[2],layers=x[3],layer=x[4];
        if(!full||full>max_slot||!layers||layers>max_slot||layer>=layers)return false;
        const auto q=full/layers;result=layer*q;next=layer==layers-1?full:(layer+1)*q;break;}
    case Mode::Admit:{
        end=11;const auto full=x[2],live=x[3],layers=x[4],layer=x[5],per=x[6],cur=x[8];
        cursor=x[7];next=x[9];admitted=x[10];
        if(!full||full>max_slot||live>full||!layers||layers>max_slot||layer>=layers||
            per>1||!slot(cur,full)||next>full||admitted>max_count||
            (!per&&cursor!=none)||(per&&cursor!=none&&cursor>full))return false;
        result=cur;
        if(cur!=none)break;
        if(per){
            const auto q=full/layers,hi=std::min(live,layer==layers-1?full:(layer+1)*q);
            if(cursor!=none&&cursor<hi){
                if(admitted==max_count)return false;
                result=cursor++;++admitted;write=1;
            }
        }else if(next<live){result=next++;write=1;}
        break;}
    case Mode::Restore:{
        end=7;const auto full=x[2],live=x[3],target=x[4],cur=x[5];admitted=x[6];
        if(!full||full>max_slot||live>full||target>=live||!slot(cur,full)||admitted>max_count)return false;
        if(cur==none){if(admitted==max_count)return false;++admitted;}
        result=target;write=1;break;}
    case Mode::Retire:{
        end=5;const auto live=x[2];admitted=x[3];
        if(live>max_slot||admitted>max_count||!x[4]||x[4]>chunk)return false;
        n=size_t(x[4]);
        for(size_t i=0;i<n;++i){
            const auto s=x[in_data+i];if(s!=none&&s>max_slot)return false;
            const bool retire=s!=none&&s>=live;
            y[out_data+i]=retire?none:s;
            if(retire){++result;if(admitted)--admitted;}
        }break;}
    }
    for(size_t i=end;i<in_data;++i)if(x[i])return false;
    for(size_t i=n;i<chunk;++i)if(x[in_data+i])return false;
    y[0]=0;y[1]=version;y[2]=marker;y[3]=result;y[4]=next;y[5]=admitted;y[6]=cursor;y[7]=write;
    return true;
}
bool blood_enabled();
bool resolve(const Input&,Plan&);
Status last_status();
uint64_t calls();
}
