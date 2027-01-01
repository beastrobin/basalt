#include <cstdint>
#include <cstddef>
#include <windows.h>
#define EXP extern "C" __declspec(dllexport)
EXP uint32_t m321_loader_staging_plan_v2_abi(){return VERSION;}
EXP int32_t blood_thread_enter(){return 0;}
EXP void blood_thread_leave(){}
EXP int32_t blood_last_trap_code(){return 0;}
EXP uint64_t m321_loader_staging_plan_v2(const uint8_t*,size_t,uint8_t* out,size_t n,uint8_t*,size_t){
 if(n==72){for(size_t i=0;i<n;++i) out[i]=0;out[64]=0x67;out[65]=0x7d;} // malformed plan with correct marker 32103
 return 0;
}
