#include "bb88_vram_status.hpp"
#include <iostream>
#include <cstdlib>
#include <string>
using namespace bb88_vram;
static int mode=0,calls=0,closes=0,lookups=0,identities=0,mems=0,counts=0;
static bool no_records=true;
static constexpr char u[]="GPU-controlled-fixture-identity";
static constexpr char p[]="00000000:01:00.0";
static nvmlDevice_t h=reinterpret_cast<nvmlDevice_t>(uintptr_t(23));
static void reset(int m){mode=m;calls=closes=lookups=identities=mems=counts=0;no_records=true;}
static nvmlReturn_t ni(){++calls;return mode==1?NVML_ERROR_UNKNOWN:NVML_SUCCESS;}
static nvmlReturn_t ns(){++closes;return mode==17?NVML_ERROR_UNKNOWN:NVML_SUCCESS;}
static nvmlReturn_t nh(const char* s,nvmlDevice_t* out){
    ++lookups;if(std::strcmp(s,u)||mode==2)return NVML_ERROR_NOT_FOUND;
    *out=mode==3?nullptr:h;return NVML_SUCCESS;
}
static nvmlReturn_t nu(nvmlDevice_t x,char* out,unsigned n){
    ++identities;if(x!=h||mode==4)return NVML_ERROR_UNKNOWN;
    if(mode==5){std::memset(out,'x',n);return NVML_SUCCESS;}
    std::strcpy(out,mode==6?"wrong":u);return NVML_SUCCESS;
}
static nvmlReturn_t np(nvmlDevice_t x,nvmlPciInfo_t* out){
    ++identities;if(x!=h||mode==7)return NVML_ERROR_UNKNOWN;
    if(mode==8){std::memset(out->busId,'x',sizeof out->busId);return NVML_SUCCESS;}
    std::strcpy(out->busId,mode==9?"wrong":p);return NVML_SUCCESS;
}
static nvmlReturn_t nx(nvmlDevice_t x,unsigned* out){
    ++identities;if(x!=h||mode==10)return NVML_ERROR_UNKNOWN;
    *out=mode==11?1:9;return NVML_SUCCESS;
}
static nvmlReturn_t nm(nvmlDevice_t x,nvmlMemory_v2_t* out){
    ++mems;if(x!=h||out->version!=nvmlMemory_v2||mode==12)return NVML_ERROR_UNKNOWN;
    out->total=mode==13?1001:1000;out->free=mode==14?UINT64_MAX:350;out->used=650;out->reserved=mode==25?651:50;return NVML_SUCCESS;
}
static nvmlReturn_t nt(nvmlDevice_t x,nvmlUtilization_t* out){
    if(x!=h||mode==15)return NVML_ERROR_UNKNOWN;out->gpu=mode==16?101:87;out->memory=20;return NVML_SUCCESS;
}
static nvmlReturn_t nc(nvmlDevice_t x,unsigned* n,nvmlProcessInfo_t* infos){
    ++counts;no_records=no_records&&n&&*n==0&&infos==nullptr;
    if(x!=h||!no_records||mode==18)return NVML_ERROR_UNKNOWN;
    *n=mode==19||mode==21?0:mode==22?UINT_MAX:3;
    return mode==19||mode==20?NVML_SUCCESS:NVML_ERROR_INSUFFICIENT_SIZE;
}
struct Lib {
    template<class T>T sym(const char* name)const{
        if(!std::strcmp(name,"nvmlInit_v2"))return reinterpret_cast<T>(&ni);
        if(!std::strcmp(name,"nvmlShutdown"))return reinterpret_cast<T>(&ns);
        if(!std::strcmp(name,"nvmlDeviceGetHandleByUUID"))return reinterpret_cast<T>(&nh);
        if(!std::strcmp(name,"nvmlDeviceGetUUID"))return reinterpret_cast<T>(&nu);
        if(!std::strcmp(name,"nvmlDeviceGetPciInfo_v3"))return reinterpret_cast<T>(&np);
        if(!std::strcmp(name,"nvmlDeviceGetIndex"))return reinterpret_cast<T>(&nx);
        if(!std::strcmp(name,"nvmlDeviceGetMemoryInfo_v2"))return reinterpret_cast<T>(&nm);
        if(!std::strcmp(name,"nvmlDeviceGetUtilizationRates"))return reinterpret_cast<T>(&nt);
        if(!std::strcmp(name,"nvmlDeviceGetComputeRunningProcesses_v3"))return reinterpret_cast<T>(&nc);
        return nullptr;
    }
};
int main(){
    unsigned n=0;auto ck=[&](bool b){++n;if(!b){std::cerr<<"FAIL "<<n<<" mode "<<mode<<"\n";std::exit(1);}};
    Pin pin;Values sentinel={9,8,7,6,5,4},out=sentinel;
    const Api api=resolve(Lib{});ck(api.ready());
    reset(0);ck(!query(api,pin,out)&&out==sentinel&&calls==0);
    pin.bind(-1,u,p,1000);ck(!pin.ok());
    pin.bind(9,std::string(64,'u'),p,1000);ck(!pin.ok());
    pin.bind(9,u,std::string(64,'p'),1000);ck(!pin.ok());
    pin.bind(9,u,p,0);ck(!pin.ok());
    pin.bind(9,std::string_view("a\0b",3),p,1000);ck(!pin.ok());
    pin.bind(9,u,p,1000);ck(pin.ok());
    reset(0);Api missing=api;missing.count=nullptr;ck(!query(missing,pin,out)&&out==sentinel&&calls==0);
    for(int m=0;m<=25;++m){
        reset(m);out=sentinel;const bool ok=query(api,pin,out);
        ck(ok==(m==0||m==19||m==23||m==24));
        ck(calls==1&&closes==(m==1?0:1));
        ck(no_records);
        if(ok)ck((out==Values{1000,350,650,50,87,m==19?0ull:3ull}));
        else ck(out==sentinel);
        if(m>=1&&m<=11)ck(mems==0&&counts==0);
    }
    ck(!valid({0,0,0,0,0,0}));ck(!valid({1000,500,501,0,0,0}));
    ck(valid({1000,500,500,1,0,0}));ck(!valid({1000,500,500,501,0,0}));
    ck(valid({1000,500,500,500,0,0}));ck(!valid({1000,1000,0,1,0,0}));
    ck(!valid({1000,500,500,0,101,0}));
    ck(valid({1000,400,500,50,0,0}));
    std::cout<<"pinned NVML controlled source "<<n<<"/"<<n<<" PASS\n";
}
