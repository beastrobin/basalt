#include "basalt/core/m325_blood_staged_batch.hpp"
#include <cstring>
#include <cstdlib>
#include <windows.h>
using namespace basalt::core::m325;
#define EXP extern "C" __declspec(dllexport)
EXP uint32_t m325_staged_batch_step_v2_abi(){const char* f=std::getenv("SOL_M325_FAULT");return f&&!std::strcmp(f,"abi")?1:2;}
EXP int32_t blood_thread_enter(){return 0;}
EXP void blood_thread_leave(){}
EXP int32_t blood_last_trap_code(){return 0;}
EXP uint64_t m325_staged_batch_step_v2(const uint8_t* p,size_t ni,uint8_t* o,size_t no,uint8_t*,size_t){
    if(ni!=sizeof(Input)||no!=sizeof(Output))return 1;
    Input in;Output out;std::memcpy(in.data(),p,ni);
    if(!stock(in,out))return 2;
    const char* f=std::getenv("SOL_M325_FAULT");
    if(!f)return 1;
    if(!std::strcmp(f,"rc"))return 99;
    if(!std::strcmp(f,"count"))out[5]=UINT64_MAX;
    else if(!std::strcmp(f,"index"))out[9]=UINT64_MAX;
    else if(!std::strcmp(f,"short"))out[5]=0;
    else if(!std::strcmp(f,"range"))out[6]=UINT64_MAX;
    else if(!std::strcmp(f,"counter"))out[4]=UINT64_MAX;
    else if(!std::strcmp(f,"marker"))out[7]=0;
    else if(!std::strcmp(f,"trap"))RaiseException(0xE0000325,0,0,nullptr);
    else return 1;
    std::memcpy(o,out.data(),no);return 0;
}
