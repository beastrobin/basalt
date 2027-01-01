#pragma once
// One-slot Inkling2 preview: real stock memory plan is required before any
// model allocation. Explicit expert cap; capacity comes from the actual plan,
// never from a presumed fixed model-size/VRAM combination.
#include <basalt/model/memory_plan.hpp>
#include <basalt/program/options.hpp>
#include <basalt/platform/memory.hpp>
#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <string_view>

namespace basalt::bridge::inkling_start {
inline constexpr int64_t context=4096, output_cap=256;
inline constexpr uint64_t GiB=1ull<<30, host_floor=16*GiB;
inline constexpr int vram_mib=4096;
inline constexpr uint64_t vram_floor=uint64_t(vram_mib)<<20;
inline constexpr int max_cache=1000000; // existing frontend ABI integer bound, not a capacity estimate
inline bool cache(std::string_view text,int& out){
    if(text.empty()||text.size()>7||text.front()=='0')return false;
    int n=0;for(char c:text){if(c<'0'||c>'9'||n>(max_cache-(c-'0'))/10)return false;n=n*10+c-'0';}
    if(n<=0||n>max_cache)return false;out=n;return true;
}
inline bool sum(std::initializer_list<uint64_t> terms,uint64_t& out){
    uint64_t n=0;for(uint64_t v:terms){if(v>UINT64_MAX-n)return false;n+=v;}out=n;return true;
}
struct Room {uint64_t physical=0,commit=0,available=0,pinnable=0,card_free=0,card_total=0;};
inline bool valid(const Room& r){return r.physical>0&&r.commit>0&&r.commit!=UINT64_MAX&&r.available>0&&r.available<=r.physical&&r.available<=r.commit&&r.pinnable>0&&r.pinnable<=r.available&&r.card_free>0&&r.card_total>=r.card_free;}
inline bool envelope(int64_t ctx,int64_t output,int requested,std::string_view text,bool draft,bool adaptive,int batch,int tb,int shared,const model::ModelDesc& d,int64_t& total){
    int parsed=0;if(ctx!=context||output!=output_cap||!cache(text,parsed)||requested!=parsed||draft||adaptive||batch!=1||tb!=1||shared!=0||d.arch!="inkling2"||d.context_length<context||d.n_layers<=0||d.n_expert<=0||d.n_layers>INT64_MAX/d.n_expert)return false;
    total=d.n_layers*d.n_expert;return parsed<=total;
}
inline void options(program::CommonOptions& o,uint64_t reserve){o.vram_reserve_mib=vram_mib;o.vram_reserve_given=true;o.ram_reserve_mib=int64_t(reserve>>20);}
inline bool bind(const program::CommonOptions& o,model::LoadRequest& l,int cap,uint64_t reserve){
    if(o.max_context!=context||o.max_new!=output_cap||o.expert_cache!=cap||o.spec!=0||!o.spec_given||!o.greedy||o.kv!="fp16"||o.batch!=1||o.serve||o.gpus.mode!=program::GpuMode::One||o.gpus.cards.size()!=1||o.gpus.cards[0].device!=0||o.vram_reserve_mib!=vram_mib||!o.vram_reserve_given||o.ram_reserve_mib!=int64_t(reserve>>20)||l.max_context!=context||l.sessions!=1||l.expert_cache!=cap||l.spec!=0||l.draft||l.kv!="fp16"||l.gpus.mode!=program::GpuMode::One||l.gpus.cards.size()!=1||l.gpus.cards[0].device!=0||l.prompt_cache_every!=0||l.vision||!l.adapters.empty())return false;
    l.vram_reserve_mib=o.vram_reserve_mib;l.vram_reserve_given=true;return true;
}
struct Need{uint64_t host=0,pinned=0,gpu=0,physical=0,commit=0,card=0;};
enum class Result { Ok, PlanRefused, PlanShape, Overflow, Resource, Query };
inline Result required(const model::MemoryPlan& p,const Room& offered,int cap,int64_t total,uint64_t reserve,Need& out){
    if(!p.reason.empty()||!p.why.empty()||p.verdict=="no")return Result::PlanRefused;
    if(!valid(offered)||reserve<host_floor||cap<=0||total<cap||p.context!=context||p.longest<context||p.kv!="fp16"||p.experts_total!=total||p.experts_total_bytes==0||p.cards.size()!=1||(p.verdict!="fits"&&p.verdict!="ram"))return Result::PlanShape;
    const auto& c=p.cards[0];const auto& h=p.host;
    if(c.device!=0||c.role!="main"||c.free!=offered.card_free||c.total!=offered.card_total||c.reclaimed!=0||c.reserve<vram_floor||c.weights==0||c.kv==0||c.kv_full<c.kv||c.workspace==0||c.vision!=0||c.experts<0||c.experts>cap||c.experts_full!=c.experts||h.experts<0||c.experts>total||h.experts!=total-c.experts||h.available!=offered.available||h.pinned==0||(h.experts>0)!=(h.expert_bytes>0)||(p.verdict=="fits")!=(h.experts==0)||(c.experts>0&&c.expert_bytes==0))return Result::PlanShape;
    Need n;
    // Spilled experts are first requested as pinned RAM by stock, even though
    // a pin refusal may fall back to pageable. Don't rely on that fallback.
    if(!sum({h.expert_bytes,h.ple,h.pinned,h.pageable},n.host)||!sum({h.expert_bytes,h.pinned},n.pinned)||!sum({c.weights,c.kv_full,c.workspace,c.runtime,c.vision,c.expert_bytes},n.gpu)||!sum({n.host,reserve},n.physical)||!sum({n.host,n.gpu,reserve},n.commit)||!sum({n.gpu,c.reserve},n.card))return Result::Overflow;
    out=n;return Result::Ok;
}
inline bool fits(const Need& n,const Room& r,uint64_t reserve){
    uint64_t pin=0;return valid(r)&&sum({n.pinned,reserve},pin)&&r.physical>=n.physical&&r.available>=n.physical&&r.pinnable>=pin&&r.commit>=n.commit&&r.card_free>=n.card;
}
// Same consumer in the real worker and deterministic fixture. The planner is
// the stock adapter's plan_memory; sample twice so a stale plan cannot pass.
template<class Sample,class Plan> Result gate(Sample sample,Plan plan,int cap,int64_t total,uint64_t reserve,Need& n){
    Room a;if(!sample(a)||!valid(a))return Result::Query;
    model::MemoryPlan p;plan(a,p);
    const auto s=required(p,a,cap,total,reserve,n);if(s!=Result::Ok)return s;
    if(!fits(n,a,reserve))return Result::Resource;
    Room z;if(!sample(z)||!valid(z)||z.card_total!=a.card_total)return Result::Query;
    return fits(n,z,reserve)?Result::Ok:Result::Resource;
}
inline bool remaining(const Room& r,uint64_t reserve){return valid(r)&&r.physical>=reserve&&r.available>=reserve&&r.pinnable>=reserve&&r.commit>=reserve&&r.card_free>=vram_floor;}
// Process-local stock RAM reserve is never lowered; it spans actual start,
// prepare, serving and native model teardown before restoring the old value.
class RamScope{
    using Get=uint64_t(*)();using Set=void(*)(uint64_t);Set set_=nullptr;uint64_t old_=0;
public:
    RamScope()=default;RamScope(const RamScope&)=delete;RamScope& operator=(const RamScope&)=delete;
    uint64_t reserve=0;
    bool enter(Get get,Set set){old_=get();reserve=std::max(old_,host_floor);if(reserve% (1ull<<20)!=0||reserve>(uint64_t(INT64_MAX)>>20)<<20)return false;set_=set;set_(reserve);return get()==reserve;}
    ~RamScope(){if(set_)set_(old_);}
};
}
