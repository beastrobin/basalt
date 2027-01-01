#pragma once
#include "basalt/core/flashnext_profile.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/models/qwen4exp/options.hpp"
#include <windows.h>
namespace basalt::flash_profile {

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
inline bool scope_env() {
    auto off=[](const char* name) {const char* v=std::getenv(name);return !v||!*v||std::string_view(v)=="0";};
    auto one=[](const char* name) {const char* v=std::getenv(name);return !v||!*v||std::string_view(v)=="1"||std::string_view(v)=="0";};
    auto exact=[](const char* name,std::string_view value) {const char* v=std::getenv(name);return !v||!*v||std::string_view(v)==value;};
    return off("BLOOD_M139_SHARED_ENGINE")&&off("BLOOD_M174_BLOOD_SCHED")&&off("BLOOD_M298_TIER_PLAN")&&
        off("BLOOD_BB88_SPEC_MODE")&&off("BLOOD_BB88_ADAPTIVE")&&off("BLOOD_BB88_SPEC_WIDTH")&&
        off("BLOOD_BB88_GENERIC_DRAFT")&&off("BLOOD_BB88_PREFILL_MODE")&&off("BLOOD_M119_PREFILL_STOCK")&&
        off("BLOOD_M120_PREFIX_REUSE")&&off("BLOOD_BB88_VRAM_ELASTIC")&&
        one("BLOOD_M164_BATCH")&&one("BLOOD_M170_TENSOR_BATCH")&&
        exact("BLOOD_M89_EXPERT_CACHE","12288")&&exact("BLOOD_BB88_VRAM_RESERVE_MIB","16384")&&
        exact("BLOOD_M122_SHORT_READ","64");
}
// The stock --gpu-plan top-level and memory fields are checked, not merely its
// exit code/hash. Partial expert placement is stock "ram", not "fits".
inline bool external_plan(const std::string& proof) {
    try {
        if(proof.empty()||proof.size()>16384)return false;
        core::Json j;std::string err;
        if(!core::parse_json(proof.data(),proof.size(),j,err))return false;
        if(!str(&j,"arch","qwen4exp")||!str(&j,"model","Qwen3.8-Flash-Next")||
           !str(&j,"mode","")||!str(&j,"error","")||!eq(&j,"spec",0)||!eq(&j,"max_context",context)||
           !one(&j,"cards"))return false;
        const auto* m=member(&j,"memory");const auto* c=one(m,"cards");
        const auto* x=member(m,"experts");const auto* ex=member(c,"experts");
        const auto* k=member(c,"kv");const auto* host=member(m,"host");
        if(!str(m,"kv","fp16")||!str(m,"verdict","ram")||!str(m,"why","")||!eq(m,"context",context)||
            !eq(x,"total",all_experts)||!eq(x,"bytes",experts_bytes)||!eq(c,"device",0)||!eq(c,"visible",0)||
            !eq(c,"reclaimed",0)||!eq(c,"reserve",card_floor)||!eq(c,"vision",0)||
            !eq(ex,"count",slots)||!eq(ex,"full",slots)||!str(host,"ple_mode","direct")||
            !eq(host,"expert_bytes",experts_bytes)||!eq(host,"ple",0))return false;
        uint64_t gpu=0,kv=0,full=0,expert=0,free=0,n=0,avail=0;
        if(!sum(c,{"weights","workspace","runtime","vision"},gpu)||!number(k,"bytes",kv)||
           !number(k,"full",full)||!kv||full>kv||!number(ex,"bytes",expert)||!expert||
           !add(gpu,kv)||!add(gpu,expert)||!number(c,"free",free)||!add(gpu,card_floor)||free<card_start||gpu>free||
           !sum(host,{"expert_bytes","ple","pinned","pageable"},n)||!number(host,"available",avail)||
           !add(n,host_floor)||avail<n)return false;
        return true;
    } catch(...) {return false;}
}

// Hold a read-only handle that refuses concurrent write/delete opens throughout
// the worker lifetime. Bounded metadata reads only; an actual plan/loader must
// also reopen read-only. The fixed hashes are not a whole-weight integrity claim.
class PackPin {
    HANDLE h_=INVALID_HANDLE_VALUE;
public:
    PackPin()=default;PackPin(const PackPin&)=delete;PackPin& operator=(const PackPin&)=delete;
    ~PackPin(){if(h_!=INVALID_HANDLE_VALUE)CloseHandle(h_);}
    bool same(const std::string& path) const {
        try {
            if(h_==INVALID_HANDLE_VALUE)return false;
            const auto w=platform::to_wide(path);
            HANDLE check=CreateFileW(w.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
            if(check==INVALID_HANDLE_VALUE)return false;
            BY_HANDLE_FILE_INFORMATION a{},b{};
            const bool ok=GetFileInformationByHandle(h_,&a)&&GetFileInformationByHandle(check,&b)&&
                a.dwVolumeSerialNumber==b.dwVolumeSerialNumber&&a.nFileIndexHigh==b.nFileIndexHigh&&
                a.nFileIndexLow==b.nFileIndexLow&&a.nFileSizeHigh==b.nFileSizeHigh&&a.nFileSizeLow==b.nFileSizeLow;
            CloseHandle(check);return ok;
        } catch(...) {return false;}
    }
    bool open_profile(const std::string& path) {
        try {
            const auto w=platform::to_wide(path);
            h_=CreateFileW(w.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
            if(h_==INVALID_HANDLE_VALUE)return false;
            LARGE_INTEGER size{};
            if(!GetFileSizeEx(h_,&size)||size.QuadPart!=196628)return false;
            std::string bytes(196628,'\0');DWORD got=0;
            return ReadFile(h_,bytes.data(),(DWORD)bytes.size(),&got,nullptr)&&got==bytes.size()&&
                sha256_hex(bytes)=="c31d790ae2274ad370e5181e680dd6b65c404bf393a3f6d7d8d5f05afd1feb50";
        } catch(...) {return false;}
    }
    bool open(const std::string& path) {
        try {
            const auto w=platform::to_wide(path);
            h_=CreateFileW(w.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
            if(h_==INVALID_HANDLE_VALUE)return false;
            LARGE_INTEGER sz{};
            if(!GetFileSizeEx(h_,&sz)||sz.QuadPart!=(LONGLONG)pack_bytes)return false;
            for(size_t i=0;i<part_count;++i){
                LARGE_INTEGER off{};off.QuadPart=(LONGLONG)parts[i].offset;
                if(!SetFilePointerEx(h_,off,nullptr,FILE_BEGIN))return false;
                std::string bytes((size_t)parts[i].size,'\0');DWORD got=0;
                if(!ReadFile(h_,bytes.data(),(DWORD)bytes.size(),&got,nullptr)||got!=bytes.size()||
                   !match(i,bytes.data(),bytes.size()))return false;
            }
            return true;
        } catch(...) {return false;}
    }
};
class RamScope {
    uint64_t previous_=0;bool entered_=false;
public:
    bool enter(){previous_=platform::ram_reserve();if(previous_>host_floor)return false;
        platform::set_ram_reserve(host_floor);entered_=true;return platform::ram_reserve()==host_floor;}
    ~RamScope(){if(entered_)platform::set_ram_reserve(previous_);}
};
inline bool live_memory(uint64_t card,uint64_t host_need=0,uint64_t gpu_need=0) {
    platform::HostMemory h;
    if(!platform::host_available_memory(h))return false;
    return rooms(h.physical_available,h.commit_available,card,host_need,gpu_need);
}
inline bool ready_floor(uint64_t card) {
    platform::HostMemory h;
    return platform::host_available_memory(h)&&h.physical_available>=host_floor&&
        h.commit_available!=~uint64_t{0}&&h.commit_available>=host_floor&&card>=card_floor;
}
inline bool bind_options(models::qwen4exp::Options& o) {
    if(o.max_context!=context||o.max_new!=cap||o.spec!=0||!o.spec_given||
       o.expert_cache!=slots||o.batch!=1||!o.serve||!o.greedy||o.kv!="fp16"||
       o.prefill_chunk!=prefill||!o.prefill_given||o.gpus.mode!=program::GpuMode::One||
       o.gpus.cards.size()!=1||o.gpus.cards[0].device!=0||o.vision_in_engine||
       o.vision||!o.adapters.empty()||o.vram_elastic||o.kv_resident!=0)return false;
    o.suffix_draft=0;o.ple_io="direct";o.ple_row_cache=0;
    o.prompt_cache=0;o.prompt_cache_every=0;o.kv_floor=core::kKvFloorFull;
    o.conversation_cache_mib=0;o.conversation_cache_disk_mib=0;
    o.adapt_every=0;o.adapt_every_given=true;
    o.vram_reserve_mib=reserve_mib;o.vram_reserve_given=true;
    o.ram_reserve_mib=(int64_t)(host_floor>>20);
    return true;
}
// Exact current stock adapter planner, same options that the following
// run_engine consumes. Only plan data copied; no model allocation here.
inline bool live_plan(models::qwen4exp::Options& o,uint64_t card,uint64_t total) {
    using namespace model;
    if(!live_memory(card))return false;
    const auto* adapter=find_adapter("qwen4exp");if(!adapter)return false;
    core::ModelFile file;std::string err;
    if(!file.open(o.model,err)||!file.load_meta(err)||!file.register_gguf_view(err))return false;
    GgufFile gguf(o.model);
    if(!adapter->validate(gguf).empty())return false;
    o.native_shards={o.model};o.plan_spec=adapter->planned_spec(o);if(o.plan_spec!=0)return false;
    o.gpus.cards[0].free=card; // fresh observed room for both planner and eventual loader
    MemoryAsk ask;ask.o=&o;ask.file=&file;ask.kv=o.kv;ask.context=context;
    ask.host_available=platform::available_memory();ask.host_pinnable=platform::known_pinnable_memory();
    if(!ask.host_available||!ask.host_pinnable)return false;
    ask.cards.push_back({0,o.gpus.cards[0].index,card,total});
    auto& req=ask.req;req.paths={o.model};req.gpus=o.gpus;req.max_context=context;req.sessions=1;
    req.expert_cache=slots;req.expert_profile=o.expert_profile;req.spec=0;req.kv=o.kv;
    req.ple_io="direct";req.ple_row_cache=0;req.kv_floor=o.kv_floor;
    req.vram_reserve_mib=reserve_mib;req.vram_reserve_given=true;
    MemoryPlan p;adapter->plan_memory(ask,p);
    if(!p.reason.empty()||!p.why.empty()||p.cards.size()!=1||p.context!=context||p.kv!="fp16"||
       p.experts_total!=all_experts||p.experts_total_bytes!=experts_bytes||p.host.expert_bytes!=experts_bytes||
       p.host.ple_mode!="direct"||p.host.ple!=0)return false;
    const auto& c=p.cards[0];
    if(c.device!=0||c.reserve!=card_floor||c.experts!=slots||c.experts_full!=slots||!c.kv||
       c.kv_full>c.kv||!c.expert_bytes||c.vision||!c.free)return false;
    uint64_t gpu=0,host=0;
    for(uint64_t n:{c.weights,c.kv,c.workspace,c.runtime,c.expert_bytes})if(!add(gpu,n))return false;
    for(uint64_t n:{p.host.expert_bytes,p.host.ple,p.host.pinned,p.host.pageable})if(!add(host,n))return false;
    std::fprintf(stderr,"bb88 FlashNext stock plan: context=%d cache=%lld/%lld host=%llu gpu=%llu reserve=%llu\n",
                 context,(long long)c.experts,(long long)c.experts_full,(unsigned long long)host,
                 (unsigned long long)gpu,(unsigned long long)c.reserve);
    return live_memory(card,host,gpu);
}
}
