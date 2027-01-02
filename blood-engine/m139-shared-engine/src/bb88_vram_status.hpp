#pragma once
// Read-only NVML v2 view of the exact card verified by the bridge worker.
// No enumeration, CUDA operation, device selection, process records or resize.
#include <nvml.h>
#include <array>
#include <cstdint>
#include <cstring>
#include <string_view>
namespace bb88_vram {
constexpr uint64_t version=1, fields=6;
struct Pin {
    int index=-1;uint64_t total=0;
    std::array<char,64> uuid{},pci{};
    void bind(int i,std::string_view u,std::string_view p,uint64_t t) noexcept {
        *this={};
        if(i<0||!t||u.empty()||p.empty()||u.size()>=uuid.size()||p.size()>=pci.size()||
           u.find('\0')!=std::string_view::npos||p.find('\0')!=std::string_view::npos)return;
        index=i;total=t;std::memcpy(uuid.data(),u.data(),u.size());std::memcpy(pci.data(),p.data(),p.size());
    }
    bool ok()const noexcept{return index>=0&&total&&uuid[0]&&pci[0];}
};
using Values=std::array<uint64_t,fields>;
template<class C> bool exact_ci(const char* observed,size_t bound,const C& expected) noexcept {
    const auto* end=static_cast<const char*>(std::memchr(observed,0,bound));
    const auto* want_end=static_cast<const char*>(std::memchr(expected.data(),0,expected.size()));
    if(!end||!want_end||end-observed!=want_end-expected.data())return false;
    const auto lc=[](char c){return c>='A'&&c<='Z'?char(c+('a'-'A')):c;};
    for(size_t i=0;i<size_t(end-observed);++i)if(lc(observed[i])!=lc(expected[i]))return false;
    return end!=observed;
}
inline bool valid(const Values& v) noexcept {
    // NVML v2 used includes both allocated and driver-reserved bytes.
    // Reserved is a subset of used, not an additive memory component.
    // Never infer a missing component or accept overflow/incoherent values.
    return v[0]>0&&v[1]<=v[0]&&v[2]<=v[0]-v[1]&&v[3]<=v[2]&&v[4]<=100&&v[5]<=1048576;
}
struct Api {
    decltype(&nvmlInit_v2) init=nullptr;
    decltype(&nvmlShutdown) shutdown=nullptr;
    decltype(&nvmlDeviceGetHandleByUUID) by_uuid=nullptr;
    decltype(&nvmlDeviceGetUUID) uuid=nullptr;
    decltype(&nvmlDeviceGetPciInfo_v3) pci=nullptr;
    decltype(&nvmlDeviceGetIndex) index=nullptr;
    decltype(&nvmlDeviceGetMemoryInfo_v2) memory=nullptr;
    decltype(&nvmlDeviceGetUtilizationRates) util=nullptr;
    decltype(&nvmlDeviceGetComputeRunningProcesses_v3) count=nullptr;
    bool ready()const noexcept{return init&&shutdown&&by_uuid&&uuid&&pci&&index&&memory&&util&&count;}
};
template<class Lib> Api resolve(const Lib& lib) {
    Api a;
    a.init=lib.template sym<decltype(a.init)>("nvmlInit_v2");
    a.shutdown=lib.template sym<decltype(a.shutdown)>("nvmlShutdown");
    a.by_uuid=lib.template sym<decltype(a.by_uuid)>("nvmlDeviceGetHandleByUUID");
    a.uuid=lib.template sym<decltype(a.uuid)>("nvmlDeviceGetUUID");
    a.pci=lib.template sym<decltype(a.pci)>("nvmlDeviceGetPciInfo_v3");
    a.index=lib.template sym<decltype(a.index)>("nvmlDeviceGetIndex");
    a.memory=lib.template sym<decltype(a.memory)>("nvmlDeviceGetMemoryInfo_v2");
    a.util=lib.template sym<decltype(a.util)>("nvmlDeviceGetUtilizationRates");
    a.count=lib.template sym<decltype(a.count)>("nvmlDeviceGetComputeRunningProcesses_v3");
    return a;
}
inline bool query(const Api& a,const Pin& p,Values& out) {
    if(!p.ok()||!a.ready()||a.init()!=NVML_SUCCESS)return false;
    struct Close {
        decltype(Api::shutdown) fn;bool closed=false;
        ~Close(){if(!closed)fn();}
        bool finish(){closed=true;return fn()==NVML_SUCCESS;}
    } close{a.shutdown};
    nvmlDevice_t h=nullptr;std::array<char,96> uuid{};nvmlPciInfo_t pci{};unsigned index=~0u;
    if(a.by_uuid(p.uuid.data(),&h)!=NVML_SUCCESS||!h||
       a.uuid(h,uuid.data(),unsigned(uuid.size()))!=NVML_SUCCESS||!exact_ci(uuid.data(),uuid.size(),p.uuid)||
       a.pci(h,&pci)!=NVML_SUCCESS||!exact_ci(pci.busId,sizeof pci.busId,p.pci)||
       a.index(h,&index)!=NVML_SUCCESS||index!=unsigned(p.index))return false;
    nvmlMemory_v2_t mem{};mem.version=nvmlMemory_v2;
    nvmlUtilization_t util{};unsigned count=0;
    if(a.memory(h,&mem)!=NVML_SUCCESS||mem.total!=p.total||
       a.util(h,&util)!=NVML_SUCCESS)return false;
    // NVML's documented count-only call never asks for process records.
    const auto rc=a.count(h,&count,nullptr);
    if(!((rc==NVML_SUCCESS&&count==0)||(rc==NVML_ERROR_INSUFFICIENT_SIZE&&count>0)))return false;
    const Values got={mem.total,mem.free,mem.used,mem.reserved,util.gpu,count};
    if(!valid(got)||!close.finish())return false;
    out=got;return true;
}
}
