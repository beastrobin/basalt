#include "basalt/core/m316_blood_merge_table.hpp"
#include "../program/tokenizer/bpe_pair.hpp"
#include <atomic>
#include <cstdlib>
#include <algorithm>
#include <limits>
namespace basalt::core::m316 {
namespace {
using namespace tokenizer_blood;
constexpr uint64_t kRankCap=4000000,marker=31603;
std::atomic<uint64_t> consumed_calls{0};
thread_local Status status=Status::Disabled;
bool fail(Status s){status=s;return false;}
}
std::uint64_t m316_calls(){return consumed_calls.load(std::memory_order_relaxed);}
Status last_status(){return status;}
void mark_consumed(Result& r){
    if(r.ok&&!r.consumed){r.consumed=true;consumed_calls.fetch_add(1,std::memory_order_relaxed);}
}
bool blood_enabled(){
#if defined(BLOOD_M316_MERGE_TABLE) && BLOOD_M316_MERGE_TABLE
    const char* e=std::getenv("BLOOD_M316_MERGE_TABLE");
    return e&&e[0]=='1'&&e[1]=='\0';
#else
    return false;
#endif
}
bool merge_table_plan(uint64_t n_merges,const std::vector<RankIn>& ranks,Result& r){
    r={};
    if(!blood_enabled())return fail(Status::Disabled);
#if defined(_WIN32) && defined(BLOOD_M316_MERGE_TABLE) && BLOOD_M316_MERGE_TABLE
    using namespace tokenizer_blood;
    if(n_merges>kRankCap||ranks.size()>n_merges)return fail(Status::Unsupported);
    for(const auto& v:ranks)if(v.li<0||v.li>INT32_MAX||v.ri<0||v.ri>INT32_MAX||v.mi<0||v.mi>INT32_MAX)
        return fail(Status::Unsupported);
    size_t cap=1024;
    while(cap<n_merges*2)cap*=2; // input cap proves safe
    size_t rank_in=0,rank_out=0,occ=0,ni=0,base=0,no=0;
    if(!mul(ranks.size(),24,rank_in)||!mul(ranks.size(),32,rank_out)||!mul(cap,8,occ)||
       !add(16,rank_in,ni)||!add(32,occ,base)||!add(base,rank_out,no))return fail(Status::Unsupported);
    try{
        std::vector<uint8_t> in(ni),out(no);
        wr(in.data(),0,n_merges);wr(in.data(),8,ranks.size());
        for(size_t i=0;i<ranks.size();++i){
            const auto& v=ranks[i];const auto b=16+i*24;
            wr(in.data(),b,uint64_t(v.li));wr(in.data(),b+8,uint64_t(v.ri));wr(in.data(),b+16,uint64_t(v.mi));
        }
        static const auto api=load("m316_merge_table_plan_v2");
        const auto st=invoke(api,in.data(),in.size(),out.data(),out.size());
        if(st!=Status::Ok)return fail(st);
        if(rd(out.data(),0)!=0||rd(out.data(),8)!=cap||rd(out.data(),16)!=cap-1||rd(out.data(),24)!=marker)
            return fail(Status::BadPlan);
        // Replay exact stock probe order into the already allocated scratch
        // occupancy region; all semantic checks precede consumer allocation.
        std::fill(out.begin()+32,out.begin()+base,0xff);
        for(size_t i=0;i<ranks.size();++i){
            const auto& v=ranks[i];const auto key=basalt::program::pair_key(int32_t(v.li),int32_t(v.ri));
            size_t slot=basalt::program::pair_slot(key,cap-1);
            size_t probes=0;
            for(;;){
                const auto current=rd(out.data(),32+slot*8);
                if(current==~0ull||current==key)break;
                if(++probes>=cap)return fail(Status::BadPlan);
                slot=(slot+1)&(cap-1);
            }
            const auto b=base+i*32;
            if(rd(out.data(),b)!=slot||rd(out.data(),b+8)!=key||
               rd(out.data(),b+16)!=i||rd(out.data(),b+24)!=uint64_t(v.mi))
                return fail(Status::BadPlan);
            wr(out.data(),32+slot*8,key);
        }
        Result valid;valid.ok=true;valid.cap=cap;valid.mask=cap-1;valid.ranks.reserve(ranks.size());
        for(size_t i=0;i<ranks.size();++i){const auto b=base+i*32;
            valid.ranks.push_back({rd(out.data(),b),rd(out.data(),b+8),rd(out.data(),b+16),rd(out.data(),b+24)});}
        r=std::move(valid);status=Status::Ok;return true;
    }catch(...){return fail(Status::Exc);}
#else
    (void)n_merges;(void)ranks;return fail(Status::DllFail);
#endif
}
}
