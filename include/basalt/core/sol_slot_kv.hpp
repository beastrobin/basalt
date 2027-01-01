#pragma once
// Qwen4 slot backing/retention decisions. All actual state and device work
// remains with the Session/Engine owner. The checked ABI carries values only.
#include <array>
#include <algorithm>
#include <cstdint>
#include <limits>

namespace basalt::core::sol_slot_kv {
enum class Phase:uint64_t { Need,Grow,Rollback,Trim,Due,Keep };
enum class Action:uint64_t { Invalid,Value,Release,ReleaseForced,Defer,Clear,Wait,Apply,Skip,ReleaseUnknown };
enum class Status {Ok,Disabled,Unsupported,DllFail,ThreadFail,Trap,BloodErr,BadPlan,Exc};
struct Plan { Action action=Action::Invalid; uint64_t value=0; };
using Snapshot=std::array<uint64_t,10>;
constexpr uint64_t upper=uint64_t(std::numeric_limits<int64_t>::max());
constexpr uint64_t marker=36211;
constexpr uint64_t capadd(uint64_t a,uint64_t b,uint64_t cap) {
    return a>=cap||b>=cap-a?cap:a+b;
}
constexpr bool tail(const Snapshot& s,size_t n) {
    for(size_t i=n;i<s.size();++i)if(s[i]!=0)return false;
    return true;
}
constexpr bool valid(const Snapshot& s) {
    for(uint64_t v:s)if(v>upper)return false;
    switch(static_cast<Phase>(s[0])){
        case Phase::Need:return tail(s,4);
        case Phase::Grow:
            return s[1]<=1&&s[2]<=1&&s[4]<=s[8]&&s[6]<=s[8]&&s[7]<=s[8]&&s[9]>0
                && (s[1]!=0||(s[3]==0&&s[4]==0&&s[5]==0&&s[6]==0));
        case Phase::Rollback:return s[1]<=1&&s[3]<=1&&s[4]<=1&&(!s[4]||s[2]==0)&&tail(s,5);
        case Phase::Trim:case Phase::Due:return s[1]<=1&&s[2]<=1&&tail(s,3);
        case Phase::Keep:return s[1]<=2&&s[2]<=1&&s[3]<=1&&tail(s,8)
             && (s[3]!=0||s[4]==0) && !(s[3]&&s[1]==0&&s[7]>upper-s[4]);
    }
    return false;
}
constexpr Plan stock(const Snapshot& s) {
    if(!valid(s))return {};
    const auto a=s[1],b=s[2],c=s[3],d=s[4],e=s[5],f=s[6],g=s[7],h=s[8],i=s[9];
    switch(static_cast<Phase>(s[0])){
        case Phase::Need:return {Action::Value,std::min(std::max(a,b),c)};
        case Phase::Grow: { // has_pos, batch, pos, held, shared, pos_need, need, max, grow
            if(!a)return {Action::Value,g};
            const auto limit=capadd(c,i,h);
            if(!b)return {Action::Value,std::max(g,limit)};
            uint64_t grown=0;
            if(e>0){
                const auto priv=d>e?d-e:0;
                if(priv>0)grown=std::min(capadd(d,std::max(priv,i/4),h),limit);
            }else grown=std::min(std::max(capadd(d,d,h),std::min(i/4,h)),limit);
            return {Action::Value,std::max(g,std::max(f,grown))};
        }
        case Phase::Rollback: {
            if(!a&&d)return {Action::ReleaseUnknown,0};
            const auto keep=a?0:b;
            return {keep==0&&(a||c)?Action::ReleaseForced:Action::Release,keep};
        }
        case Phase::Trim:return {a&&b?Action::Defer:Action::Clear,0};
        case Phase::Due:return {a?Action::Wait:b?Action::Apply:Action::Skip,0};
        case Phase::Keep: // batch class, primary, positive, positions, floor, needed, grow
            if(!c)return {Action::Value,a<=1&&b?e:0};
            if(a==0)return {Action::Value,d+g};
            return {Action::Value,a==1&&b?std::max(f,e):f};
    }
    return {};
}
bool resolve(const Snapshot&,Plan&);
bool blood_enabled();
Status last_status();
uint64_t calls();
inline Plan decide(const Snapshot& s){
#if defined(BLOOD_SOL_QWEN_SLOT_KV) && BLOOD_SOL_QWEN_SLOT_KV
    Plan p;
    if(resolve(s,p))return p;
#endif
    return stock(s);
}
constexpr uint64_t word(int64_t v){return v<0?upper+1:uint64_t(v);}
inline int64_t position_need(int64_t pos,int64_t max,int seg) {
    if(pos<0||max<0||seg<0)return -1;
    // Same min(pos+2*seg+64,max) without signed overflow.
    return int64_t(capadd(uint64_t(pos),2ull*uint64_t(seg)+64ull,uint64_t(max)));
}
inline Plan need(int64_t pos,int64_t minimum,int64_t max){
    return decide({uint64_t(Phase::Need),word(pos),word(std::max<int64_t>(0,minimum)),word(max)});
}
inline Plan growth(bool has_pos,bool batch,int64_t pos,int64_t held,int64_t shared,int64_t pos_need,
                   int64_t need,int64_t max,int64_t grow){
    return decide({uint64_t(Phase::Grow),has_pos,batch,word(pos),word(held==-1?0:held),word(shared),word(pos_need),
                   word(need),word(max),word(grow)});
}
inline Plan rollback(bool poisoned,int64_t old,bool extra_slot){
    return decide({uint64_t(Phase::Rollback),poisoned,word(old==-1?0:old),extra_slot,old==-1});
}
inline Plan trim(bool valid_slot,bool loan){return decide({uint64_t(Phase::Trim),valid_slot,loan});}
inline Plan due(bool loan,bool pending){return decide({uint64_t(Phase::Due),loan,pending});}
inline Plan keep(int batch,int slot,int64_t pos,int64_t floor,int64_t needed,int64_t grow){
    return decide({uint64_t(Phase::Keep),batch<=0?0ull:batch==1?1ull:2ull,slot==0,pos>0,
                   word(std::max<int64_t>(0,pos)),word(floor),word(pos>0?needed:0),word(grow)});
}
}
