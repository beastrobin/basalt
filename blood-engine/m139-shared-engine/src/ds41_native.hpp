#pragma once
#include "basalt/core/ds41_pinned_pack.hpp"
#include "basalt/model/ds41_router_plan_guard.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/program/options.hpp"
#include <windows.h>
namespace basalt::ds41_profile {

inline const core::Json* member(const core::Json* j,const char* key) {
    return j&&j->is_object()?j->get(key):nullptr;
}
inline bool number(const core::Json* j,const char* key,uint64_t& n) {
    const auto* v=member(j,key);
    if(!v||v->type!=core::Json::Type::Int||v->neg)return false;
    n=v->u;return true;
}
inline bool eq(const core::Json* j,const char* key,uint64_t n) {
    uint64_t got=0;return number(j,key,got)&&got==n;
}
inline bool str(const core::Json* j,const char* key,std::string_view s) {
    const auto* v=member(j,key);return v&&v->is_string()&&v->s==s;
}
inline const core::Json* one(const core::Json* j,const char* key) {
    const auto* v=member(j,key);
    return v&&v->is_array()&&v->count==1&&v->items.size()==1?&v->items[0]:nullptr;
}
inline bool sum(const core::Json* j,std::initializer_list<const char*> keys,uint64_t& n) {
    n=0;for(auto k:keys){uint64_t v=0;if(!number(j,k,v)||!add(n,v))return false;}return true;
}
inline bool host_bytes(uint64_t expert,uint64_t ple,uint64_t pinned,uint64_t pageable,uint64_t& all) {
    if(expert>experts_bytes || expert%one_each || ple!=0)return false;
    all=expert;return add(all,ple)&&add(all,pinned)&&add(all,pageable);
}
// Stock --gpu-plan: explicit cap, partial expert residency, full-context cache retention.
// File homes/copies mean host expert bytes are not necessarily raw uncached experts.
inline bool external_plan(const std::string& proof) {
    try {
        if(proof.empty()||proof.size()>16384)return false;
        core::Json j;std::string err;
        if(!core::parse_json(proof.data(),proof.size(),j,err))return false;
        if(!str(&j,"arch","deepseek41")||!str(&j,"model","DeepSeek-V4.1-Flash")||
           !str(&j,"mode","")||!str(&j,"error","")||!eq(&j,"spec",0)||!eq(&j,"max_context",context)||
           !one(&j,"cards"))return false;
        const auto* m=member(&j,"memory");const auto* c=one(m,"cards");
        const auto* x=member(m,"experts");const auto* ex=member(c,"experts");
        const auto* k=member(c,"kv");const auto* host=member(m,"host");
        if(!str(m,"kv","fp16")||!str(m,"verdict","ram")||!str(m,"why","")||!eq(m,"context",context)||
           !eq(x,"total",all_experts)||!eq(x,"bytes",experts_bytes)||
           !eq(m,"planner_calls",1)||!eq(m,"router_budget",model::kDs41RouterBudget)||
           !eq(m,"routers_admitted",model::kDs41RouterCount)||!eq(c,"device",0)||!eq(c,"visible",0)||
           !eq(c,"reclaimed",0)||!eq(c,"reserve",card_floor)||!eq(c,"vision",0)||
           !eq(ex,"count",slots)||!eq(ex,"full",slots)||!eq(ex,"bytes",cache_bytes)||
           !str(host,"ple_mode","direct")||!eq(host,"experts",all_experts-slots))return false;
        uint64_t gpu=0,kv=0,full=0,free=0,hostneed=0,expert=0,ple=0,pinned=0,pageable=0,avail=0;
        uint64_t router_read=0;
        if(!number(m,"router_read_requested_bytes",router_read)||router_read<model::kDs41RouterCount*model::kDs41RouterChunk||
           router_read>model::kDs41RouterBudget||router_read%model::kDs41RouterChunk)return false;
        if(!sum(c,{"weights","workspace","runtime","vision"},gpu)||!number(k,"bytes",kv)||
           !number(k,"full",full)||!kv||full<kv||!add(gpu,full)||!add(gpu,cache_bytes)||
           !number(c,"free",free)||!add(gpu,card_floor)||free<card_start||gpu>free||
           !number(host,"expert_bytes",expert)||!number(host,"ple",ple)||!number(host,"pinned",pinned)||
           !number(host,"pageable",pageable)||!host_bytes(expert,ple,pinned,pageable,hostneed)||
           !number(host,"available",avail))return false;
        hostneed=std::max(hostneed,host_base);
        return add(hostneed,host_margin)&&add(hostneed,host_floor)&&avail>=std::max(hostneed,physical_start);
    } catch(...) {return false;}
}

inline bool bind_options(program::CommonOptions& o,const std::string& ranking) {
    if(o.max_context!=context||o.max_new!=cap||o.spec!=0||!o.spec_given||o.expert_cache!=slots||
       o.batch!=1||o.serve||!o.greedy||o.kv!="fp16"||o.gpus.mode!=program::GpuMode::One||
       o.gpus.cards.size()!=1||o.gpus.cards[0].device!=0||o.vision||o.vision_in_engine||
       !o.adapters.empty()||o.kv_host_vmm||o.kv_host_vmm_auto||o.mmap_experts||o.kv_resident!=0||
       o.resident_budget!=0||o.resident_budget_given||ranking.empty())return false;
    o.expert_profile=ranking;o.suffix_draft=0;o.ple_io="direct";o.engram_cache_rows=0;
    o.prompt_cache=0;o.prompt_cache_every=0;o.kv_floor=core::kKvFloorFull;
    o.conversation_cache_mib=0;o.conversation_cache_disk_mib=0;
    o.vram_reserve_mib=reserve_mib;o.vram_reserve_given=true;o.ram_reserve_mib=(int64_t)(host_floor>>20);
    return true;
}
inline bool bind_request(const program::CommonOptions& o,model::LoadRequest& req,const std::string& profile_dir) {
    if(o.spec!=0||!o.spec_given||o.resident_budget!=0||o.resident_budget_given||req.draft||req.spec!=0||
       req.max_context!=context||req.sessions!=1||req.expert_cache!=slots||req.kv!="fp16"||
       req.paths.size()!=1||req.paths[0]!=o.model||req.vision||!req.adapters.empty()||
       req.gpus.mode!=program::GpuMode::One||req.gpus.cards.size()!=1||req.gpus.cards[0].device!=0||
       req.resident_budget!=0||profile_dir.empty()||o.expert_profile.empty())return false;
    req.expert_profile=o.expert_profile;req.profile_dir=profile_dir;req.ple_io=o.ple_io;
    req.ple_row_cache=o.engram_cache_rows;req.kv_floor=o.kv_floor;
    req.vram_reserve_mib=o.vram_reserve_mib;req.vram_reserve_given=o.vram_reserve_given;
    req.prompt_cache_every=0;
    return req.ple_io=="direct"&&req.ple_row_cache==0&&req.kv_floor==core::kKvFloorFull&&
           req.vram_reserve_given&&req.vram_reserve_mib==reserve_mib&&
           !req.kv_host_vmm&&!req.kv_host_vmm_auto&&!req.mmap_experts&&req.kv_resident==0;
}
// This exact stock adapter plan may inspect router payloads. Its invocation is gated
// by operator acceptance of an actual separately-authorized stock plan and current
// resource/identity checks. One exact context, no largest-context binary searches.
struct PlanNeed {uint64_t host=0,gpu=0;};
inline bool live_plan(const model::ModelAdapter& adapter,program::CommonOptions& o,
                      model::LoadRequest& req,const core::ModelFile& file,const PackPin& pin,uint64_t card,uint64_t total,PlanNeed& need) {
    need={};
    if(!live_memory(card)||!scope_env()||adapter.planned_spec(o)!=0)return false;
    o.plan_spec=0;o.gpus.cards[0].free=card;req.gpus=o.gpus;
    model::MemoryAsk ask;ask.o=&o;ask.req=req;ask.file=&file;ask.kv=o.kv;ask.context=context;
    ask.host_available=platform::available_memory();ask.host_pinnable=platform::known_pinnable_memory();
    if(!ask.host_available||!ask.host_pinnable||!*ask.host_pinnable)return false;
    ask.cards.push_back({0,o.gpus.cards[0].index,card,total});
    model::Ds41RouterReadGuard guard(router_gguf_offset,router_gguf_bytes,[&pin](int fd){return pin.same_fd(fd);});
    ask.ds41_router_guard=&guard;
    model::MemoryPlan p;adapter.plan_memory(ask,p);
    if(!guard.complete())return false;
    std::fprintf(stderr,"bb88 DS41 plan bounded: calls=%llu routers=%llu requested=%llu budget=%llu\n",
        (unsigned long long)guard.calls(),(unsigned long long)guard.admitted(),
        (unsigned long long)guard.requested_bytes(),(unsigned long long)model::kDs41RouterBudget);
    if(!p.reason.empty()||!p.why.empty()||p.cards.size()!=1||p.context!=context||p.kv!="fp16"||
       p.experts_total!=all_experts||p.experts_total_bytes!=experts_bytes||
       p.host.experts!=all_experts-slots||p.host.ple_mode!="direct"||p.host.ple!=0)return false;
    const auto& c=p.cards[0];
    if(c.device!=0||c.reserve!=card_floor||c.experts!=slots||c.experts_full!=slots||!c.kv||
       c.kv_full<c.kv||c.expert_bytes!=cache_bytes||c.vision||c.free!=card)return false;
    uint64_t gpu=0,host=0;
    for(uint64_t n:{c.weights,c.kv_full,c.workspace,c.runtime,c.expert_bytes})if(!add(gpu,n))return false;
    if(!host_bytes(p.host.expert_bytes,p.host.ple,p.host.pinned,p.host.pageable,host))return false;
    std::fprintf(stderr,"bb88 DS41 stock plan: context=%d cache=%lld/%lld host=%llu gpu=%llu reserve=%llu\n",
                 context,(long long)c.experts,(long long)c.experts_full,(unsigned long long)host,
                 (unsigned long long)gpu,(unsigned long long)c.reserve);
    if(!live_memory(card,host,gpu))return false;
    need={host,gpu};return true;
}
}
