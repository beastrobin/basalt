#pragma once
// FileReads whole-buffered-batch owner (distinct from M318 direct piece
// retry). Checked fixed ABI; native retains I/O, pointers, publication,
// mutex/CV and the actual direct reader.
#include <array>
#include <cstddef>
#include <cstdint>
#include <climits>
namespace basalt::core::sol_buffered {
constexpr size_t max_blobs=512;
constexpr uint64_t version=1,marker=900103;
enum class Action:uint64_t {ZeroReady,Read,Reject};
enum class Status {Ok,Disabled,Unsupported,DllFail,ThreadFail,Trap,BloodErr,BadPlan,Exc};
using BatchInput=std::array<uint64_t,4+4*max_blobs>;
using BatchOutput=std::array<uint64_t,6+5*max_blobs>;
using FinishInput=std::array<uint64_t,4+max_blobs>;
using FinishOutput=std::array<uint64_t,6>;
static_assert(sizeof(BatchInput)==16416&&sizeof(BatchOutput)==20528&&sizeof(FinishInput)==4128&&sizeof(FinishOutput)==48);
inline bool valid_span(uint64_t off,uint64_t bytes,bool dst) {
    return bytes==0||(dst&&off<=INT64_MAX&&bytes<=uint64_t(INT64_MAX)-off);
}
inline Action action(uint64_t off,uint64_t bytes,bool dst) {
    return !bytes?Action::ZeroReady:valid_span(off,bytes,dst)?Action::Read:Action::Reject;
}
inline bool stock_batch(const BatchInput& in,BatchOutput& out) {
    out={};const auto n=in[1],direct=in[2];
    if(in[0]!=version||n>max_blobs||direct>1||in[3])return false;
    out[1]=version;out[2]=marker;out[3]=direct;out[4]=n;
    // Direct branch makes no claim about its separate piece planner.
    const auto used=direct?0:n;
    out[5]=used;
    for(size_t i=0;i<used;++i){
        const auto off=in[4+4*i],bytes=in[5+4*i],dst=in[6+4*i],state=in[7+4*i];
        if(dst>1||state>1)return false;
        out[6+5*i]=i;out[7+5*i]=off;out[8+5*i]=bytes;
        out[9+5*i]=uint64_t(action(off,bytes,dst!=0));out[10+5*i]=state;
    }
    for(size_t i=4+4*used;i<in.size();++i)if(in[i])return false;
    return true;
}
inline bool stock_finish(const FinishInput& in,FinishOutput& out){
    out={};const auto n=in[1];if(in[0]!=version||n>max_blobs||in[2]||in[3])return false;
    bool ok=true;for(size_t i=0;i<n;++i){if(in[4+i]>1)return false;ok=ok&&in[4+i]!=0;}
    for(size_t i=4+n;i<in.size();++i)if(in[i])return false;
    out[1]=version;out[2]=marker;out[3]=n;out[4]=ok?1:0;return true;
}
bool enabled();
bool batch(const BatchInput&,BatchOutput&);
bool finish(const FinishInput&,FinishOutput&);
Status last_status();
uint64_t plan_calls();
uint64_t finish_calls();
void note_plan_consumed();
void note_finish_consumed();
}
