#pragma once
// Scoped metadata-only single-card NVFP4 HY4 planning. This is not start
// authorization: all payload-dependent router representation is unknown.
#include "models/hy4flash/pack.hpp"
#include "basalt/core/mf60_61_host_checks.hpp"
#include "basalt/core/alloc_granule.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/program/options.hpp"
#include "basalt/platform/memory.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <map>
#include <sstream>
#include <string_view>
namespace basalt::models::hy4flash::metadata_plan {
using core::mf6061::add;using core::mf6061::mul;
inline constexpr uint64_t MiB=1ull<<20,GiB=1ull<<30,meta_cap=16*MiB,layout_cap=4096,context=4096,output=256;
inline constexpr int layers=42,moe=41,experts=512,top=16,width=3072,latent=1536,ff=1536;
inline constexpr uint64_t blob=3ull*latent*ff/64*36+16,expert_bytes=blob*experts*moe;
inline bool requested(){const char* p=std::getenv("BLOOD_HY4_METADATA_PLAN");return p&&*p&&std::string_view(p)!="0";}
inline bool ds41_requested(){return std::getenv("BLOOD_DS41_PLAN_ONLY_AUTH")||
    std::getenv("BLOOD_DS41_PLAN_ONLY_PROFILE")||std::getenv("BLOOD_DS41_PLAN_ONLY_PACK_HEADER_SHA256");}
inline std::string model_arg(int argc,char** argv){
    for(int i=1;i+1<argc;++i)if(std::string_view(argv[i])=="--model")return argv[i+1];
    return {};
}
inline bool scope(){
    if(ds41_requested())return false;
    const char* p=std::getenv("BLOOD_HY4_METADATA_PLAN");
    if(!p||std::string_view(p)!="1")return false;
    const char* mask=std::getenv("CUDA_VISIBLE_DEVICES");
    // The external process guard must verify the actual UUID/PCI; never choose
    // another card here. Refuse ambiguous/wide masks before device setup.
    if(!mask)return false;
    const std::string_view dev(mask);
    if(dev.size()!=40||!dev.starts_with("GPU-"))return false;
    for(size_t i=4;i<dev.size();++i){
        const char c=dev[i];
        if(i==12||i==17||i==22||i==27){if(c!='-')return false;}
        else if(!((c>='0'&&c<='9')||(c>='a'&&c<='f')||(c>='A'&&c<='F')))return false;
    }
    if(const char* e=std::getenv("BLOOD_ERNIE55_METADATA_PLAN");e&&*e&&std::string_view(e)!="0")return false;
    for(const char* key:{"BLOOD_M203_BLOOD_PACK","BLOOD_M204_BLOOD_JSON","BLOOD_SOL_PLATFORM_MEMORY",
        "BLOOD_M298_TIER_PLAN","BLOOD_M249_CTX_POLICY","BLOOD_MF7_HY4FLASH_SESSION"}){
        const char* v=std::getenv(key);if(v&&*v&&std::string_view(v)!="0")return false;}
    return true;
}
inline bool cache_text(std::string_view s,int& n){
    if(s.empty()||s.size()>5||s[0]=='0')return false;
    int v=0;for(char ch:s){if(ch<'0'||ch>'9')return false;v=v*10+ch-'0';}
    if(v<moe*top||v>moe*experts||v%moe!=0)return false;n=v;return true;
}
// This deliberately permits one native CLI plan-only spelling, not a serve
// subcommand, not any launch flag, arbitrary profile, or diagnostic override.
inline bool args(int argc,char** argv){
    if(!scope())return false;
    const std::map<std::string_view,std::string_view> fixed={
      {"--gpu","0"},{"--max-context","4096"},{"--max-new","256"},{"--spec","0"},{"--suffix-draft","0"},
      {"--kv","fp16"},{"--ple-io","direct"},{"--ple-row-cache","0"},{"--ram-reserve-mib","65536"},{"--vram-reserve-mib","16384"},{"--max-running","1"},
      {"--kv-pool","full"},{"--prompt-cache","0"},{"--conversation-cache-mib","0"},{"--conversation-cache-disk-mib","0"},
      {"--serve",""},{"--gpu-plan",""},{"--greedy",""}};
    std::map<std::string_view,bool> seen;
    for(int i=1;i<argc;++i){std::string_view k(argv[i]);if(!seen.emplace(k,true).second)return false;
        if(k=="--model"){if(i+1>=argc||!*argv[i+1]||std::string_view(argv[i+1]).starts_with("--"))return false;++i;continue;}
        if(k=="--expert-cache"){int n=0;if(i+1>=argc||!cache_text(argv[++i],n))return false;continue;}
        auto f=fixed.find(k);if(f==fixed.end())return false;
        if(!f->second.empty()&&(i+1>=argc||std::string_view(argv[++i])!=f->second))return false;
    }
    if(!seen.count("--model")||!seen.count("--expert-cache"))return false;
    for(auto& [k,v]:fixed)if(!seen.count(k))return false;return true;
}
// Before reading any named section. Header parser bounds each individual
// extent; it does not certify mutual disjointness or unique names. Otherwise
// an apparent metadata read could overlap a real tensor/weight extent.
inline bool section_ranges(const std::vector<core::ModelFile::Section>& sections,uint64_t bytes,const std::string& path){
    if(path.empty()||sections.empty()||sections.size()>32||bytes<core::kHeaderBytes||bytes>256*GiB)return false;
    std::map<std::string,bool> names;
    std::vector<std::pair<uint64_t,uint64_t>> ranges;
    for(const auto& s:sections){
        if(s.name.empty()||!names.emplace(s.name,true).second||s.part!=0||s.path!=path||
           !s.bytes||s.offset<core::kHeaderBytes||s.offset%core::kSectionAlign||
           s.offset>bytes||s.bytes>bytes-s.offset)return false;
        // The subtraction check guarantees no wrap in the exclusive end.
        ranges.emplace_back(s.offset,s.offset+s.bytes);
    }
    std::sort(ranges.begin(),ranges.end());
    for(size_t i=1;i<ranges.size();++i)if(ranges[i-1].second>ranges[i].first)return false;
    return true;
}
inline bool cap_file(const core::ModelFile& f){
    auto bounded=[&](const char* n,uint64_t cap){auto* s=f.find(n);return s&&s->bytes&&s->bytes<=cap;};
    return f.pack_bytes()==158746168309ull&&f.part_paths().size()==1&&f.part_paths()[0]==f.path()&&section_ranges(f.sections(),f.pack_bytes(),f.path())&&
        bounded("meta",meta_cap)&&bounded("experts.layout",layout_cap)&&bounded("gguf",32*GiB)&&
        f.find("experts")&&f.find("experts")->bytes==expert_bytes&&
        f.find("engram")&&f.find("engram")->bytes==63360615936ull&&
        f.find("meta")->offset==158741823488ull&&f.find("meta")->bytes==4344821&&
        f.find("experts.layout")->offset==84634763264ull&&f.find("experts.layout")->bytes==1307;
}
inline bool uint(const core::Json* j,uint64_t& n){
    if(!j||j->type!=core::Json::Type::Int||j->neg)return false;n=j->u;return true;
}
inline bool eq(const core::Json* j,uint64_t n){uint64_t v=0;return uint(j,v)&&v==n;}
inline bool boolish(const core::Json& j){return j.type==core::Json::Type::Bool||eq(&j,0)||eq(&j,1);}
inline bool bvalue(const core::Json& j){return j.type==core::Json::Type::Bool?j.b:j.u!=0;}
inline bool exact_meta_json(const core::Json& m,uint64_t gb,uint64_t eb){
    const auto *a=m.get("arch"),*k=m.get("gguf_kv"),*g=m.get("geometry"),*ts=m.get("tensors"),*e=m.get("engram");
    if(!a||!a->is_string()||a->s!="hy4flash"||!k||!k->is_object()||!g||!g->is_object()||!ts||!ts->is_object()||
       ts->members.size()!=1257||!e||!e->is_object()||gb!=8003244544ull||eb!=63360615936ull)return false;
    const auto* kind=k->get("general.architecture");if(!kind||!kind->is_string()||kind->s!="hy4flash")return false;
    for(auto [key,val]:std::initializer_list<std::pair<const char*,uint64_t>>{
        {"block_count",42},{"leading_dense_block_count",1},{"embedding_length",3072},{"expert_count",512},
        {"expert_feed_forward_length",1536},{"expert_latent_length",1536},{"expert_shared_count",1},
        {"attention.key_length_mla",256},{"attention.value_length_mla",256},{"attention.kv_lora_rank",512},
        {"rope.dimension_count",64},{"hyper_connection.count",4},{"attention.indexer.kpool",4},
        {"attention.indexer.key_length",128},{"context_length",1048576}})
        if(!eq(g->get(key),val))return false;
    if(const auto* n=g->get("nextn_predict_layers");n&&!eq(n,0))return false;
    for(auto [key,ceiling]:std::initializer_list<std::pair<const char*,uint64_t>>{
        {"feed_forward_length",262144},{"attention.q_lora_rank",65536},{"attention.sliding_window",1048576},
        {"expert_used_count",16},{"attention.indexer.head_count",1024},{"attention.indexer.top_k",1048576}}){
        uint64_t v=0;if(!uint(g->get(key),v)||!v||v>ceiling)return false;
        if(std::string_view(key)=="attention.indexer.top_k"&&(v<4||v%4))return false;}
    const auto* h=g->get("attention.head_count");const auto* s=g->get("attention.sliding_window_pattern");const auto* idx=g->get("attention.indexer.types");
    auto arr=[](const core::Json* j){return j&&j->is_array()&&j->count==42&&j->items.size()==42;};
    if(!arr(h)||!arr(s)||!arr(idx))return false;
    int sparse=0;for(size_t l=0;l<42;++l){uint64_t nh=0;if(!uint(&h->items[l],nh)||!nh||nh>1024||nh%8||
        !boolish(s->items[l])||!boolish(idx->items[l])||bvalue(s->items[l])==bvalue(idx->items[l]))return false;
        sparse+=bvalue(idx->items[l]);}if(sparse!=12)return false;
    for(const char* key:{"expert_weights_scale","attention.layer_norm_rms_epsilon","hyper_connection.epsilon","hyper_connection.magnitude","rope.freq_base","rope.freq_base_swa"}){
        if(const auto* v=g->get(key);v&&(!v->is_number()||!std::isfinite(v->num())||std::abs(v->num())>1e12))return false;}
    if(const auto* v=g->get("swiglu_clamp_exp");v){if(!v->is_array()||v->count>42||v->count!=v->items.size())return false;for(auto& q:v->items)if(!q.is_number()||!std::isfinite(q.num())||std::abs(q.num())>1e12)return false;}
    const auto* tok=k->get("tokenizer.ggml.tokens");if(tok&&tok->is_array()){if(tok->count!=120832)return false;}
    else if(!eq(g->get("vocab_size"),120832))return false;
    const auto* sec=e->get("section");if(!sec||!sec->is_string()||sec->s!="engram"||!eq(e->get("rows"),660006416)||
       !eq(e->get("type_id"),43)||!eq(e->get("row_bytes"),96)||!eq(e->get("row_values"),96))return false;
    const auto* els=e->get("ple.layers");if(!els||!els->is_array()||els->count!=4||els->items.size()!=4)return false;
    for(size_t l=0;l<4;++l)if(!eq(&els->items[l],1+l*10))return false;
    std::map<std::string,std::vector<std::pair<uint64_t,uint64_t>>> ranges;
    uint64_t dense=0,embedding=0;bool engram=false,head=false;
    for(const auto& [name,d]:ts->members){
        uint64_t ty=0,off=0,nb=0;const auto* sh=d.get("shape");const auto* jsec=d.get("section");
        if(!d.is_object()||name.empty()||!uint(d.get("type_id"),ty)||!uint(d.get("offset"),off)||!uint(d.get("bytes"),nb)||
            !nb||!sh||!sh->is_array()||sh->items.empty()||sh->items.size()>4||sh->count!=sh->items.size()||(jsec&&!jsec->is_string()))return false;
        const std::string sect=jsec?jsec->s:"gguf";const auto lim=sect=="gguf"?gb:sect=="engram"?eb:0;
        if(!lim||off>lim||nb>lim-off)return false;
        uint64_t block=ty==8?32:1,unit=ty==8?34:ty==30?2:ty==0?4:ty==43?1:0,bytes=0,first=0;
        if(!unit)return false;
        for(size_t i=0;i<sh->items.size();++i){uint64_t v=0;if(!uint(&sh->items[i],v)||!v||v>INT64_MAX)return false;
          if(i==0){first=v;if(v%block||!mul(v/block,unit,bytes))return false;}else if(!mul(bytes,v,bytes))return false;}
        if(bytes!=nb)return false;
        if(sect=="engram"){if(engram||name!="per_layer_token_embd.weight"||ty!=43||off||nb!=eb||sh->items.size()!=2||first!=96||!eq(&sh->items[1],660006416))return false;engram=true;}
        else{
          if(ty==43)return false;
          if(name=="token_embd.weight"||name=="output.weight"){
            if(sh->items.size()!=2||first!=3072||!eq(&sh->items[1],120832))return false;
            if(name=="token_embd.weight"){if(ty!=8||embedding)return false;embedding=nb;}
            else{if(ty!=30||head)return false;head=true;if(!add(dense,nb,dense))return false;}
          }else if(!add(dense,nb,dense))return false;}
        ranges[sect].push_back({off,off+nb});
    }
    for(auto& [name,r]:ranges){std::sort(r.begin(),r.end());for(size_t i=1;i<r.size();++i)if(r[i-1].second>r[i].first)return false;}
    return engram&&head&&embedding==394395648ull&&dense==7607634228ull;
}
inline bool exact_meta(const core::ModelFile& f){return cap_file(f)&&exact_meta_json(f.meta(),f.find("gguf")->bytes,f.find("engram")->bytes);}
inline bool exact_layout(std::string_view text){
    std::string want="# experts v6: layer gu_type d_type offset blob_bytes (n_expert 512, total "+std::to_string(expert_bytes)+"); an NVFP4 blob ends in FP32 {s_gate, s_up, s_down, 0}\n";
    for(int l=1;l<layers;++l)want+=std::to_string(l)+" 40 40 "+std::to_string(uint64_t(l-1)*experts*blob)+" "+std::to_string(blob)+"\n";
    return text==want;
}
struct DenseBound{uint64_t stock=0,upper=0,embedding_pinned=0;uint64_t routers=0,tensors=0;};
// Exact stock sizing contract for supported tensor types and conversions. The
// supplied Past uses the actual MMQ owner in the planner; never queries data.
template<class Past> bool charge(const TensorRef& t,uint64_t& lo,uint64_t& hi,Past past){
    if(t.shape.empty()||t.shape.size()>4||!t.shape[0]||t.shape[0]>INT64_MAX)return false;
    const uint64_t block=t.type==8?32:1,unit=t.type==8?34:t.type==30?2:t.type==0?4:0;
    if(!unit||t.shape[0]%block)return false;
    uint64_t expected=0;if(!mul(t.shape[0]/block,unit,expected))return false;
    for(size_t i=1;i<t.shape.size();++i)if(!t.shape[i]||!mul(expected,t.shape[i],expected))return false;
    if(expected!=t.bytes||!expected)return false;
    uint64_t lower=expected,upper=expected;int lt=t.type,ut=t.type;
    const bool head=t.name=="output.weight"&&t.type==30&&t.shape.size()==2&&t.shape[0]%32==0;
    const bool router=t.type==0&&t.name.size()>std::string_view("ffn_gate_inp.weight").size()&&t.name.ends_with("ffn_gate_inp.weight");
    if(head){uint64_t elems=0;if(!mul(t.shape[0],t.shape[1],elems)||!mul(elems/32,34,lower))return false;upper=lower;lt=ut=8;}
    if(router){lower/=2;lt=30;}
    auto rounded=[&](uint64_t b,int ty,uint64_t& out){uint64_t bytes;if(!add(b,past(ty,(int64_t)t.shape[0]),bytes))return false;
        const uint64_t q=bytes>MiB?2*MiB:512;if(bytes>UINT64_MAX-q+1)return false;out=core::cuda_malloc_bytes(bytes);return true;};
    return rounded(lower,lt,lo)&&rounded(upper,ut,hi)&&hi>=lo;
}
template<class Past> bool dense(const Pack& p,DenseBound& b,Past past){
    DenseBound z;
    if(p.geo.n_layers!=42||p.geo.n_dense!=1||p.geo.n_embd!=3072||p.geo.n_vocab!=120832||
       p.geo.n_expert!=512||p.geo.n_latent!=1536||p.geo.n_ff_exp!=1536||p.experts.size()!=42)return false;
    for(int l=1;l<layers;++l){const auto& e=p.experts[size_t(l)];if(!e.present||e.gu_type!=40||e.d_type!=40||e.has_per_expert()||
       e.offset!=uint64_t(l-1)*experts*blob||e.blob_bytes!=blob)return false;}
    uint64_t declared=0;for(const auto& [name,t]:p.tensors){
        if(t.name!=name)return false;
        if(name=="per_layer_token_embd.weight")continue;
        uint64_t lo=0,hi=0;if(!charge(t,lo,hi,past))return false;
        if(name=="token_embd.weight"){z.embedding_pinned=t.bytes;continue;}
        if(t.type==0&&name.size()>std::string_view("ffn_gate_inp.weight").size()&&name.ends_with("ffn_gate_inp.weight"))++z.routers;
        if(!add(declared,t.bytes,declared)||!add(z.stock,lo,z.stock)||!add(z.upper,hi,z.upper))return false;
        ++z.tensors;
    }
    if(z.embedding_pinned!=394395648ull||declared!=7607634228ull||!z.routers||z.routers>42||z.tensors!=1255||z.upper>64*GiB)return false;
    b=z;return true;
}
inline constexpr uint64_t host_floor=64*GiB,card_floor=16*GiB;
// Planner preflight only, not an allocation-fit guarantee. Windows has a
// separate commit bound; absent/unknown query is not a pass in this scope.
inline bool host_room(const platform::HostMemory& h,uint64_t reserve){
    return reserve==host_floor&&h.physical_available>=host_floor&&
      h.commit_available!=UINT64_MAX&&h.commit_available>=host_floor&&
      h.available>=host_floor&&h.pinnable>=host_floor;
}
inline bool selected(const model::MemoryAsk& a){
    const auto& r=a.req;const auto* o=a.o;
    return scope()&&o&&o->gpu_plan&&o->serve&&o->greedy&&o->spec_given&&o->spec==0&&o->suffix_draft==0&&
      o->max_new==output&&o->max_context==context&&o->ram_reserve_mib==65536&&o->vram_reserve_given&&o->vram_reserve_mib==16384&&
      r.paths.size()==1&&r.gpus.mode==program::GpuMode::One&&r.gpus.cards.size()==1&&r.gpus.cards[0].device==0&&
      a.cards.size()==1&&a.cards[0].device==0&&a.cards[0].visible==0&&a.cards[0].reclaimed==0&&a.cards[0].free<=a.cards[0].total&&a.cards[0].free>=card_floor&&
      a.host_available>=host_floor&&a.host_pinnable&&*a.host_pinnable>=host_floor&&
      r.sessions==1&&r.spec==0&&!r.draft&&!r.vision&&r.adapters.empty()&&r.resident_budget==0&&r.kv_resident==0&&
      r.expert_cache>=moe*top&&r.expert_cache<=moe*experts&&r.expert_cache%moe==0&&r.ple_io=="direct"&&r.ple_row_cache==0&&!r.kv_host_vmm&&!r.kv_host_vmm_auto&&!r.mmap_experts&&r.prompt_cache_every==0&&r.max_context==context&&
      a.context==context&&r.kv=="fp16"&&a.kv=="fp16"&&r.kv_floor==core::kKvFloorFull;
}
}
