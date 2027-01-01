#pragma once
#include "basalt/core/inkling_real_profile.hpp"
#include "inkling_start_limits.hpp"
#include "flashnext_native.hpp" // existing generic JSON helpers and bounded SHA
#include "basalt/platform/file.hpp"
#include <windows.h>
namespace basalt::inkling_profile {
namespace ik=basalt::bridge::inkling_start;
using flash_profile::member;using flash_profile::number;using flash_profile::eq;
using flash_profile::str;using flash_profile::one;
inline bool scope_env(){
    auto off=[](const char* n){const char* p=std::getenv(n);return !p||!*p||std::string_view(p)=="0";};
    auto exact=[](const char* n,std::string_view v){const char* p=std::getenv(n);return p&&std::string_view(p)==v;};
    auto one_slot=[](const char* n){const char* p=std::getenv(n);return !p||!*p||std::string_view(p)=="0"||std::string_view(p)=="1";};
    for(const char* n:{"BLOOD_M139_SHARED_ENGINE","BLOOD_M174_BLOOD_SCHED","BLOOD_BB88_SPEC_MODE",
        "BLOOD_BB88_ADAPTIVE","BLOOD_BB88_SPEC_WIDTH","BLOOD_BB88_GENERIC_DRAFT","BLOOD_BB88_PREFILL_MODE",
        "BLOOD_M119_PREFILL_STOCK","BLOOD_M120_PREFIX_REUSE","BLOOD_BB88_VRAM_ELASTIC","BLOOD_M175_NATIVE_PACKREAD",
        "BLOOD_M203_BLOOD_PACK","BLOOD_M204_BLOOD_JSON","BLOOD_SOL_PLATFORM_MEMORY","BLOOD_MF10_INKLING2_SESSION",
        "BLOOD_MF16_INKLING2_SESSION_STATE","BLOOD_MF17_INKLING2_DECODE_FORWARD_PROMPT",
        "BLOOD_MF42_INKLING2_CPU_EXPERTS_ADAPTER_LIFECYCLE","BLOOD_MF45_INKLING2_DFLASH2_DSPARK_HOST_PLANNING"})if(!off(n))return false;
    return one_slot("BLOOD_M164_BATCH")&&one_slot("BLOOD_M170_TENSOR_BATCH")&&
           exact("BLOOD_M89_EXPERT_CACHE","3072")&&exact("BLOOD_INKLING_ANSWER_ROOM","0");
}
inline bool external_plan(const std::string& proof){
    try{
        if(proof.empty()||proof.size()>16384)return false;
        core::Json j;std::string err;if(!core::parse_json(proof.data(),proof.size(),j,err))return false;
        if(!str(&j,"arch","inkling2")||!str(&j,"model","Inkling 2 Mini")||!str(&j,"mode","")||
           !str(&j,"error","")||!eq(&j,"spec",0)||!eq(&j,"max_context",context)||!one(&j,"cards"))return false;
        const auto* m=member(&j,"memory");const auto* c=one(m,"cards");const auto* ex=member(c,"experts");
        const auto* k=member(c,"kv");const auto* h=member(m,"host");const auto* tot=member(m,"experts");
        if(!str(m,"kv","fp16")||!str(m,"verdict","fits")||!str(m,"why","")||!eq(m,"context",context)||
           !eq(tot,"total",slots)||!eq(tot,"bytes",experts_bytes)||!eq(c,"device",0)||!eq(c,"visible",0)||
           !str(c,"role","main")||!eq(c,"reclaimed",0)||!eq(c,"reserve",uint64_t(reserve_mib)<<20)||
           !eq(c,"vision",0)||!eq(ex,"count",slots)||!eq(ex,"full",slots)||
           !eq(h,"experts",0)||!eq(h,"expert_bytes",0))return false;
        uint64_t dense=0,kv=0,full=0,exp=0,work=0,run=0,free=0,card_total=0,host=0,avail=0,pin=0,gpu=0;
        if(!number(c,"weights",dense)||!dense||!number(k,"bytes",kv)||!kv||!number(k,"full",full)||full<kv||
           !number(ex,"bytes",exp)||exp<experts_bytes||!number(c,"workspace",work)||!work||!number(c,"runtime",run)||
           !number(c,"free",free)||!number(c,"total",card_total)||free>card_total||free<card_start||
           !number(h,"pinned",pin)||!pin||!flash_profile::sum(h,{"expert_bytes","ple","pinned","pageable"},host)||
           !eq(h,"total",host)||!number(h,"available",avail)||avail<ram_start||
           !ik::sum({dense,full,exp,work,run,card_floor},gpu)||gpu>free||
           !ik::sum({host,host_floor},host)||host>avail)return false;
        return true;
    }catch(...){return false;}
}
class PackPin {
    HANDLE h_=INVALID_HANDLE_VALUE;
public:
    PackPin()=default;PackPin(const PackPin&)=delete;PackPin& operator=(const PackPin&)=delete;
    ~PackPin(){if(h_!=INVALID_HANDLE_VALUE)CloseHandle(h_);}
    bool same(const std::string& path)const{
        try{
            if(h_==INVALID_HANDLE_VALUE)return false;
            auto w=platform::to_wide(path);
            HANDLE c=CreateFileW(w.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
            if(c==INVALID_HANDLE_VALUE)return false;
            BY_HANDLE_FILE_INFORMATION a{},b{};
            bool ok=GetFileInformationByHandle(h_,&a)&&GetFileInformationByHandle(c,&b)&&
                a.dwVolumeSerialNumber==b.dwVolumeSerialNumber&&a.nFileIndexHigh==b.nFileIndexHigh&&
                a.nFileIndexLow==b.nFileIndexLow&&a.nFileSizeHigh==b.nFileSizeHigh&&a.nFileSizeLow==b.nFileSizeLow;
            CloseHandle(c);return ok;
        }catch(...){return false;}
    }
    bool open(const std::string& path){
        try{
            if(h_!=INVALID_HANDLE_VALUE)return false;
            auto w=platform::to_wide(path);
            h_=CreateFileW(w.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
            if(h_==INVALID_HANDLE_VALUE)return false;
            LARGE_INTEGER size{};if(!GetFileSizeEx(h_,&size)||size.QuadPart!=(LONGLONG)pack_bytes)return false;
            for(size_t i=0;i<part_count;++i){
                LARGE_INTEGER off{};off.QuadPart=(LONGLONG)parts[i].offset;
                if(!SetFilePointerEx(h_,off,nullptr,FILE_BEGIN))return false;
                std::string bytes((size_t)parts[i].size,'\0');DWORD got=0;
                if(!ReadFile(h_,bytes.data(),(DWORD)bytes.size(),&got,nullptr)||got!=bytes.size()||!match(i,bytes.data(),bytes.size()))return false;
            }
            return true;
        }catch(...){return false;}
    }
};
inline bool start_room(const ik::Room& r){return ik::valid(r)&&r.physical>=ram_start&&r.available>=ram_start&&
    r.pinnable>=ram_start&&r.commit>=commit_start&&r.card_free>=card_start;}
inline bool strict_plan(const model::MemoryPlan& p){return p.verdict=="fits"&&p.experts_total==slots&&
    p.experts_total_bytes==experts_bytes&&p.cards.size()==1&&p.cards[0].experts==slots&&
    p.cards[0].experts_full==slots&&p.cards[0].expert_bytes>=experts_bytes&&
    p.host.experts==0&&p.host.expert_bytes==0;}
inline bool guarded_need(const ik::Need& n,const ik::Room& r,uint64_t reserve){
    uint64_t c=0;return start_room(r)&&ik::fits(n,r,reserve)&&ik::sum({n.gpu,card_floor},c)&&r.card_free>=c;
}
inline bool runtime_room(const ik::Room& r,uint64_t reserve){return ik::remaining(r,reserve)&&r.card_free>=card_floor;}
inline bool runtime_floor(uint64_t card){
    platform::HostMemory h;const auto floor=std::max(host_floor,platform::ram_reserve());
    return platform::host_available_memory(h)&&h.physical_available>=floor&&h.available>=floor&&
        h.pinnable>=floor&&h.commit_available!=UINT64_MAX&&h.commit_available>=floor&&card>=card_floor;
}
}
