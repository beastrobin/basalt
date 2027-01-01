
// Test-only mock ABI faults, no engine or GPU.
#include <windows.h>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <cstdlib>
static const char* mode(){const char* e=std::getenv("M323_TEST_FAULT");return e?e:"";}
static bool eq(const char* s){return std::strcmp(mode(),s)==0;}
extern "C" __declspec(dllexport) int32_t blood_thread_enter(){return eq("thread")?-1:0;}
extern "C" __declspec(dllexport) void blood_thread_leave(){}
extern "C" __declspec(dllexport) int32_t blood_last_trap_code(){return eq("runtime_trap")?1:0;}
extern "C" __declspec(dllexport) uint64_t m323_loader_task_dispatch_plan_v2(
 const uint8_t* in,size_t ni,uint8_t* out,size_t no,uint8_t*,size_t){
 if(eq("native_trap"))RaiseException(0xE0000323,0,0,nullptr);
 if(eq("unsupported"))return 2;
 if(eq("rc"))return 1;
 if(!in||!out||ni!=64||no!=64)return 1;
 uint64_t v[8]{};std::memcpy(v,in,64);
 const uint64_t rf=v[3]<=v[2]/2 && v[1]>=v[2]-v[3];
 const uint64_t dr=v[5]&&v[4]>0;
 const uint64_t rem=v[6]<v[4];
 uint64_t x[8]={2,0,dr==0?0ULL:(rf&&rem?1ULL:2ULL),rf,dr,rem,0,32312};
 if(eq("version"))x[0]=1;
 if(eq("code"))x[1]=1;
 if(eq("path"))x[2]=3;
 if(eq("flag"))x[3]=2;
 if(eq("reserved"))x[6]=1;
 if(eq("marker"))x[7]=0;
 std::memcpy(out,x,64);return 0;
}

