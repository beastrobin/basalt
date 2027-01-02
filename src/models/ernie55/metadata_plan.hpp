#pragma once
// Scoped metadata-only single-card MXFP4 ERNIE planning. This is not start
// authorization: all payload-dependent router representation is unknown.
#include "models/ernie55/pack.hpp"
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
namespace basalt::models::ernie55::metadata_plan {
using core::mf6061::add;using core::mf6061::mul;
inline constexpr uint64_t MiB=1ull<<20,GiB=1ull<<30,meta_cap=16*MiB,layout_cap=4096,context=2048,output=64;
inline constexpr int layers=43,moe=42,experts=512,top=10,width=4096,latent=2048,ff=2048;
inline constexpr uint64_t blob=3ull*latent*ff/32*17,expert_bytes=blob*experts*moe;
inline bool requested(){const char* p=std::getenv("BLOOD_ERNIE55_METADATA_PLAN");return p&&*p&&std::string_view(p)!="0";}
inline bool ds41_requested(){return std::getenv("BLOOD_DS41_PLAN_ONLY_AUTH")||
    std::getenv("BLOOD_DS41_PLAN_ONLY_PROFILE")||std::getenv("BLOOD_DS41_PLAN_ONLY_PACK_HEADER_SHA256");}
inline std::string model_arg(int argc,char** argv){
    for(int i=1;i+1<argc;++i)if(std::string_view(argv[i])=="--model")return argv[i+1];
    return {};
}
inline bool scope(){
    if(ds41_requested())return false;
    const char* p=std::getenv("BLOOD_ERNIE55_METADATA_PLAN");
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
    for(const char* key:{"BLOOD_M203_BLOOD_PACK","BLOOD_M204_BLOOD_JSON","BLOOD_SOL_PLATFORM_MEMORY",
        "BLOOD_MF9_ERNIE55_SESSION","BLOOD_MF18_ERNIE55_DECODE_FORWARD_PROMPT","BLOOD_MF41_ERNIE55_PACK_LOADER_METADATA",
        "BLOOD_MF44_ERNIE55_SESSION_RING_LIFECYCLE","BLOOD_MF65_ERNIE55_SESSION_INIT_CARD_HOST","BLOOD_MF60_ERNIE55_SESSION_HOST","BLOOD_MF61_ERNIE55_DSPARK_HOST",
        "BLOOD_M298_TIER_PLAN","BLOOD_M249_CTX_POLICY","BLOOD_MF15_ERNIE55_SESSION_STATE"}){const char* s=std::getenv(key);if(s&&*s&&std::string_view(s)!="0")return false;}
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
      {"--gpu","0"},{"--max-context","2048"},{"--max-new","64"},{"--spec","0"},{"--suffix-draft","0"},
      {"--kv","fp16"},{"--ram-reserve-mib","65536"},{"--vram-reserve-mib","16384"},{"--max-running","1"},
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
    return f.part_paths().size()==1&&f.part_paths()[0]==f.path()&&section_ranges(f.sections(),f.pack_bytes(),f.path())&&
        bounded("meta",meta_cap)&&bounded("experts.layout",layout_cap)&&bounded("gguf",32*GiB)&&
        f.find("experts")&&f.find("experts")->bytes==expert_bytes;
}
inline bool uint(const core::Json* j,uint64_t& n){
    if(!j||j->type!=core::Json::Type::Int||j->neg)return false;n=j->u;return true;
}
inline bool eq(const core::Json* j,uint64_t n){uint64_t v=0;return uint(j,v)&&v==n;}
inline bool exact_meta_json(const core::Json& m,uint64_t gguf_bytes){
    if(!gguf_bytes||gguf_bytes>32*GiB)return false;const auto* a=m.get("arch");const auto* k=m.get("gguf_kv");const auto* t=m.get("tensors");
    if(!a||!a->is_string()||a->s!="ernie55"||!k||!k->is_object()||!t||!t->is_object()||t->members.empty()||t->members.size()>4096)return false;
    const auto* arch=k->get("general.architecture");if(!arch||!arch->is_string()||arch->s!="ernie55")return false;
    auto at=[&](const char* n){return k->get(std::string("ernie55.")+n);};
    // Stock MXFP4 preview geometry from shipped model docs/consumer. No other
    // shapes, quantization families or peer placements are qualified by this plan.
    for(auto [key,val]:std::initializer_list<std::pair<const char*,uint64_t>>{
        {"block_count",layers},{"first_k_dense_replace",1},{"embedding_length",width},{"feed_forward_length",14336},
        {"attention.sliding_window",128},{"attention.head_count",64},{"attention.head_count_kv",1},{"attention.key_length",512},
        {"attention.value_length",512},{"attention.q_lora_rank",1024},{"attention.kv_lora_rank",512},{"attention.output_group_count",8},
        {"attention.output_lora_rank",1024},{"rope.dimension_count",64},{"rope.scaling.original_context_length",65536},
        {"mla.head_count",64},{"mla.q_lora_rank",1024},{"mla.kv_lora_rank",512},{"mla.qk_nope_head_dim",192},
        {"mla.qk_rope_head_dim",64},{"mla.v_head_dim",256},{"attention.indexer.head_count",64},{"attention.indexer.key_length",128},
        {"attention.indexer.top_k",2048},{"expert_count",experts},{"expert_used_count",top},{"expert_shared_count",1},
        {"expert_feed_forward_length",ff},{"expert_latent_length",latent},{"hyper_connection.count",4},{"hyper_connection.sinkhorn_iterations",20}})
        if(!eq(at(key),val))return false;
    uint64_t ctx=0,nv=0; if(!uint(at("context_length"),ctx)||ctx<context||ctx>1048576)return false;
    const auto* vocab=k->get("tokenizer.ggml.tokens");
    if(vocab&&vocab->is_array())nv=vocab->count;else if(!uint(at("vocab_size"),nv))return false;
    if(nv<256||nv>524288)return false;
    if(const auto* n=at("vocab_size");n&&!eq(n,nv))return false;
    // The bounded MXFP4 preview has 37 HCA layers and six MLA-DSA
    // layers at indices 7,14,...,42. Stock Geometry::is_dsa treats <=0
    // as DSA, but this diagnostic qualifies only the exact -2 vector.
    const auto* ratios=at("attention.compress_ratios");
    if(!ratios||!ratios->is_array()||ratios->count!=layers||ratios->items.size()!=layers)return false;
    for(size_t i=0;i<ratios->items.size();++i){
        const auto& q=ratios->items[i];
        if(i!=0&&i%7==0){if(q.type!=core::Json::Type::Int||!q.neg||q.u!=2)return false;}
        else if(!eq(&q,128))return false;
    }
    // Integer fields above are exact before stock narrowing; required floating
    // metadata must fit finite float. The DSpark subtree is NOT used by spec0.
    for(const char* key:{"attention.layer_norm_rms_epsilon","rope.freq_base","attention.compress_rope_freq_base",
        "rope.scaling.factor","rope.scaling.beta_fast","rope.scaling.beta_slow","expert_gate_softcap","expert_up_softcap","hyper_connection.epsilon"}){
        const auto* q=at(key);if(!q||!q->is_number()||!std::isfinite(q->num())||std::abs(q->num())>1e12)return false;}
    for(const char* key:{"expert_weights_norm","has_flashindexer"}){const auto* v=at(key);if(!v||v->type!=core::Json::Type::Bool)return false;}
    std::vector<std::pair<uint64_t,uint64_t>> ranges;
    for(const auto& [name,d]:t->members){
        uint64_t ty=0,off=0,n=0;const auto* sh=d.get("shape");
        if(!d.is_object()||name.empty()||!uint(d.get("type_id"),ty)||(ty!=0&&ty!=8&&ty!=30)||
           !uint(d.get("offset"),off)||!uint(d.get("bytes"),n)||!n||off>gguf_bytes||n>gguf_bytes-off||
           !sh||!sh->is_array()||sh->items.empty()||sh->items.size()>4)return false;
        if(sh->count!=sh->items.size())return false;
        if(auto* sec=d.get("section");sec&&(!sec->is_string()||sec->s!="gguf"))return false;
        const uint64_t block=ty==8?32:1,unit=ty==8?34:ty==30?2:4;
        uint64_t expected=0;
        for(size_t i=0;i<sh->items.size();++i){
            uint64_t v=0;if(!uint(&sh->items[i],v)||!v||v>INT64_MAX)return false;
            if(i==0){if(v%block||!mul(v/block,unit,expected))return false;}
            else if(!mul(expected,v,expected))return false;
        }
        if(expected!=n)return false;
        ranges.emplace_back(off,off+n);
    }
    std::sort(ranges.begin(),ranges.end());
    for(size_t i=1;i<ranges.size();++i)if(ranges[i-1].second>ranges[i].first)return false;
    return true;
}
inline bool exact_meta(const core::ModelFile& f){return cap_file(f)&&exact_meta_json(f.meta(),f.find("gguf")->bytes);}
inline bool exact_layout(const std::string& text){
    std::istringstream in(text);std::string line;int l=1,version=0;
    while(std::getline(in,line)){
        if(!line.empty()&&line.back()=='\r')line.pop_back();if(line.empty())continue;
        if(line.starts_with("# experts v")){if(version||l!=1||line.size()<13)return false;
            if(line[11]=='6'&&(line[12]==':'||line[12]==' '))version=6;
            else if(line[11]=='7'&&(line[12]==':'||line[12]==' '))version=7;else return false;continue;}
        if(line[0]=='#')continue;
        std::istringstream q(line);int layer=0,gu=0,d=0,up=39;uint64_t at=0,n=0;std::string extra;
        if(!version||!(q>>layer>>gu>>d>>at>>n)||(version==7&&!(q>>up))||q>>extra||
           layer!=l||l>=layers||gu!=39||d!=39||up!=39||at!=uint64_t(l-1)*experts*blob||n!=blob)return false;
        ++l;
    }
    return l==layers;
}
struct DenseBound{uint64_t stock=0,upper=0,mapped_embedding=0;uint64_t routers=0,tensors=0;};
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
template<class Past> bool dense_ranges(const Pack& p,uint64_t off,uint64_t lim,DenseBound& b,Past past){
    DenseBound z;std::vector<std::pair<uint64_t,uint64_t>> ranges;
    uint64_t seen=0;
    if(p.geo.n_vocab<256||p.geo.n_vocab>524288)return false;
    for(const auto& [name,t]:p.tensors){
        if(t.name!=name||t.offset<off||t.offset-off>lim||t.bytes>lim-(t.offset-off)||t.offset>UINT64_MAX-t.bytes)return false;
        uint64_t lo=0,hi=0;if(!charge(t,lo,hi,past))return false;
        ranges.emplace_back(t.offset,t.offset+t.bytes);
        if(name=="token_embd.weight"||name=="output.weight"){
            if(t.type!=30||t.shape.size()!=2||t.shape[0]!=width||t.shape[1]!=uint64_t(p.geo.n_vocab))return false;
            if(name=="token_embd.weight"){z.mapped_embedding=t.bytes;continue;}}
        if(name.ends_with("ffn_gate_inp.weight")){
            if(t.type!=0||t.shape.size()!=2||t.shape[0]!=width||t.shape[1]!=2*experts)return false;
            bool found=false;for(int l=1;l<layers;++l)if(name=="blk."+std::to_string(l)+".ffn_gate_inp.weight"){seen|=uint64_t(1)<<(l-1);found=true;break;}
            if(!found)return false;++z.routers;
        }
        if(!add(z.stock,lo,z.stock)||!add(z.upper,hi,z.upper))return false;++z.tensors;
    }
    std::sort(ranges.begin(),ranges.end());for(size_t i=1;i<ranges.size();++i)if(ranges[i-1].second>ranges[i].first)return false;
    if(seen!=((uint64_t(1)<<moe)-1)||z.routers!=moe||!z.mapped_embedding||!p.find("output.weight")||z.upper>64*GiB)return false;
    b=z;return true;
}
template<class Past> bool dense(const Pack& p,DenseBound& b,Past past){
    const auto* gg=p.file.find("gguf");
    return gg&&dense_ranges(p,gg->offset,gg->bytes,b,past);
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
      r.expert_cache>=moe*top&&r.expert_cache<=moe*experts&&r.expert_cache%moe==0&&r.max_context==context&&
      a.context==context&&r.kv=="fp16"&&a.kv=="fp16"&&r.kv_floor==core::kKvFloorFull;
}
}
