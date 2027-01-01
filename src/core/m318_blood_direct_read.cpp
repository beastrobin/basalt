// M318 v2: checked IO plan/completion ABI; no IO or device activity.
#include "basalt/core/m318_blood_direct_read.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <limits>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif
namespace {
using basalt::core::m318::Status;
std::atomic<uint64_t> g_calls{0};
thread_local Status g_status=Status::Disabled;
bool fail(Status s){g_status=s;return false;}
bool accepted(){g_status=Status::Ok;g_calls.fetch_add(1,std::memory_order_relaxed);return true;}
constexpr uint64_t cap=1000000,max_u=std::numeric_limits<uint64_t>::max();
#if defined(_WIN32) && defined(BLOOD_M318_DIRECT_READ) && BLOOD_M318_DIRECT_READ
using Fn=uint64_t(*)(const uint8_t*,size_t,uint8_t*,size_t,uint8_t*,size_t);
struct Api{Fn plan{},step{};int32_t(*enter)(){};void(*leave)(){};int32_t(*trap)(){};};
const Api& api() noexcept {
    static const Api a=[]() noexcept -> Api{
        HMODULE h=LoadLibraryExW(L"blood_m193.dll",nullptr,LOAD_LIBRARY_SEARCH_APPLICATION_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);
        if(!h)return {};
        Api x{reinterpret_cast<Fn>(GetProcAddress(h,"m318_direct_read_plan_v2")),
              reinterpret_cast<Fn>(GetProcAddress(h,"m318_complete_step_v2")),
              reinterpret_cast<int32_t(*)()>(GetProcAddress(h,"blood_thread_enter")),
              reinterpret_cast<void(*)()>(GetProcAddress(h,"blood_thread_leave")),
              reinterpret_cast<int32_t(*)()>(GetProcAddress(h,"blood_last_trap_code"))};
        if(!x.plan||!x.step||!x.enter||!x.leave||!x.trap){FreeLibrary(h);return {};}
        return x;
    }();
    return a;
}
uint64_t call_raw(Fn f,const uint8_t* in,size_t in_n,uint8_t* out,size_t out_n,uint8_t* err,size_t err_n,bool& trap) {
    __try{return f(in,in_n,out,out_n,err,err_n);}
    __except(EXCEPTION_EXECUTE_HANDLER){trap=true;return 1;}
}
bool run(bool plan,const uint64_t* in,size_t ni,uint64_t* out,size_t no){
    const auto& a=api();
    if(!a.plan)return fail(Status::DllFail);
    if(a.enter()!=0)return fail(Status::ThreadFail);
    struct Exit{const Api& a;~Exit(){a.leave();}} exit{a};
    std::array<uint8_t,512> err{};bool trap=false;uint64_t rc=1;
    try{rc=call_raw(plan?a.plan:a.step,reinterpret_cast<const uint8_t*>(in),ni*8,reinterpret_cast<uint8_t*>(out),no*8,err.data(),err.size(),trap);}
    catch(...){return fail(Status::Exc);}
    if(trap||a.trap()!=0)return fail(Status::Trap);
    if(rc!=0)return fail(rc==2?Status::Unsupported:Status::BloodErr);
    return true;
}
#endif
}
namespace basalt::core::m318 {
Status last_status(){return g_status;}
uint64_t m318_calls(){return g_calls.load(std::memory_order_relaxed);}
bool blood_enabled(){
#if defined(BLOOD_M318_DIRECT_READ) && BLOOD_M318_DIRECT_READ
    const char* e=std::getenv("BLOOD_M318_DIRECT_READ");
    return e&&e[0]=='1'&&e[1]=='\0';
#else
    return false;
#endif
}
bool direct_read_plan(const std::vector<BlobIn>& blobs,uint64_t align,uint64_t piece,bool aligned,uint64_t depth,PlanResult& r){
    r={};if(!blood_enabled())return fail(Status::Disabled);
#if defined(_WIN32) && defined(BLOOD_M318_DIRECT_READ) && BLOOD_M318_DIRECT_READ
    const size_t n=blobs.size();
    if(n>cap||align!=4096||piece!=262144||depth!=96)return fail(Status::Unsupported);
    try{
        uint64_t total=0;std::vector<uint64_t> counts(n);
        for(size_t i=0;i<n;i++){
            const auto& b=blobs[i];
            if(b.dst_align>=align)return fail(Status::Unsupported);
            if(!b.bytes)continue;
            if(b.off>max_u-b.bytes||b.off+b.bytes>max_u-piece-align)return fail(Status::Unsupported);
            const uint64_t at=b.off/align*align,span=b.off+b.bytes-at;
            counts[i]=span/piece+(span%piece!=0);
            if(counts[i]>cap-total)return fail(Status::Unsupported);
            total+=counts[i];
        }
        std::vector<uint64_t> in(5+n*3),out(3+n+total*7);
        in[0]=n;in[1]=align;in[2]=piece;in[3]=aligned;in[4]=depth;
        for(size_t i=0;i<n;i++){in[5+i*3]=blobs[i].off;in[6+i*3]=blobs[i].bytes;in[7+i*3]=blobs[i].dst_align;}
        if(!run(true,in.data(),in.size(),out.data(),out.size()))return false;
        if(out[0]!=0||out[1]!=total||out[2]!=31812)return fail(Status::BadPlan);
        PlanResult c;c.pieces.reserve(total);c.pending=counts;size_t p=0;
        for(size_t i=0;i<n;i++){
            const auto& b=blobs[i];
            if(out[3+i]!=counts[i])return fail(Status::BadPlan);
            uint64_t at=b.off/align*align;const uint64_t end=b.off+b.bytes;
            for(uint64_t j=0;j<counts[i];j++,p++,at+=piece){
                const uint64_t lo=std::max(at,b.off),hi=std::min(at+piece,end);
                const uint64_t from=aligned?at:lo,stop=aligned?(hi+align-1)/align*align:hi;
                const uint64_t dst=lo-b.off;
                const bool direct=from==lo&&stop==hi&&(!aligned||(b.dst_align+dst%align)%align==0);
                const auto* q=out.data()+3+n+p*7;
                // Verify exact ranges/ownership before exposing any plan to actual IO.
                if(q[0]!=from||q[1]!=stop-from||q[2]!=lo-from||q[3]!=hi-lo||q[4]!=dst||
                   q[5]!=uint64_t(direct)||q[6]!=i)return fail(Status::BadPlan);
                c.pieces.push_back({q[0],q[1],q[2],q[3],q[4],q[5],q[6]});
            }
        }
        c.total_pieces=total;c.ok=true;r=std::move(c);return accepted();
    }catch(...){return fail(Status::Exc);}
#else
    (void)blobs;(void)align;(void)piece;(void)aligned;(void)depth;return fail(Status::DllFail);
#endif
}
bool complete_step(uint64_t mode,uint64_t completion_ok,uint64_t bytes,uint64_t direct,uint64_t skip,
                   uint64_t copy,uint64_t length,uint64_t pending,uint64_t blob_ok,uint64_t cache_ok,StepResult& s){
    s={};if(!blood_enabled())return fail(Status::Disabled);
#if defined(_WIN32) && defined(BLOOD_M318_DIRECT_READ) && BLOOD_M318_DIRECT_READ
    if(mode>1||completion_ok>1||direct>1||blob_ok>1||cache_ok>1||!pending||!length||
       length>262144||!copy||skip>length||copy>length-skip||(direct&&(skip||copy!=length)))return fail(Status::Unsupported);
    const std::array<uint64_t,10> in{mode,completion_ok,bytes,direct,skip,copy,length,pending,blob_ok,cache_ok};
    std::array<uint64_t,6> out{};
    if(!run(false,in.data(),in.size(),out.data(),out.size()))return false;
    const uint64_t branch=mode?2:completion_ok&&direct&&bytes==length?0:completion_ok&&!direct&&bytes>=skip+copy?1:2;
    const bool landed=mode||branch!=2;const uint64_t remain=pending-uint64_t(landed);
    const bool next_ok=blob_ok&&(!mode||cache_ok);
    if(out[0]!=0||out[1]!=branch||out[2]!=remain||out[3]!=uint64_t(landed&&remain==0)||
       out[4]!=uint64_t(next_ok)||out[5]!=31813)return fail(Status::BadPlan);
    s={true,out[0],out[1],out[2],out[3],out[4]};return accepted();
#else
    (void)mode;(void)completion_ok;(void)bytes;(void)direct;(void)skip;(void)copy;(void)length;
    (void)pending;(void)blob_ok;(void)cache_ok;return fail(Status::DllFail);
#endif
}
}
