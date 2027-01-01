#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <windows.h>
#define EXPORT extern "C" __declspec(dllexport)
static thread_local bool entered=false;
static thread_local int trap=0,cdtrap=0;
static int fault(){char e[16]{};return GetEnvironmentVariableA("MF5759_TEST_FAULT",e,sizeof(e))?std::atoi(e):0;}
EXPORT int32_t blood_thread_enter(){if(fault()==7)return 1;if(entered)return 1;entered=true;trap=cdtrap=0;return 0;}
EXPORT void blood_thread_leave(){entered=false;}
EXPORT int32_t blood_last_trap_code(){return trap;}
EXPORT int32_t blood_cdylib_last_trap(){return cdtrap;}
static uint32_t version(){if(fault()==9)trap=1;if(fault()==10)cdtrap=1;
#ifdef TEST_WRONG
 return 2;
#elif defined(TEST_ZERO)
 return 0;
#else
 return 1;
#endif
}
#ifndef TEST_NOVERSION
EXPORT uint32_t mf57_glm5next_pack_host_abi(){return version();}
EXPORT uint32_t mf58_glm5next_adapter_host_abi(){return version();}
EXPORT uint32_t mf59_glm5next_prompt_moe_host_abi(){return version();}
#endif
static uint64_t rd(const uint8_t*p,size_t i){uint64_t v;std::memcpy(&v,p+8*i,8);return v;}
static uint64_t run(int which,const uint8_t* p,size_t n,uint8_t* o,size_t z,uint8_t* e,size_t ez){
 if(!entered||n<16||z!=8)return 1;
 auto mode=rd(p,0),a=rd(p,1),b=n>=24?rd(p,2):0,c=n>=32?rd(p,3):0,d=n>=40?rd(p,4):0,v=n>=48?rd(p,5):0,f=n>=56?rd(p,6):0,g=n>=64?rd(p,7):0;
 uint64_t r=0;
 if(which==57){switch(mode){case 0:r=(!a||b)?1:(c&&d==v);break;case 1:r=(int64_t)a>=0&&(int64_t)a<(int64_t)b&&(c<7||f==d)&&d&&v&&g;break;case 2:r=!a?0:(a!=2||(int64_t)b<=0||c>v||d>v-c?2:1);break;case 3:r=a==3&&b==c&&d==v;break;case 4:r=a>0&&b>0&&a==c;break;}}
 if(which==58){r=mode==0?(a?2:1):1;}
 if(which==59){switch(mode){case 0:r=b%a?b+a-b%a:b;break;case 1:r=a&&b&&c&&d&&v&&f;break;case 2:r=a?d*(b+512+(v+1)*4+c):0;break;case 6:r=a&1;break;}}
 switch(fault()){case 1:return 0;case 2:std::memcpy(o,&r,1);return 0;case 3:return 2;case 4:std::memset(e,'X',ez);return 1;case 5:trap=1;break;case 6:cdtrap=1;break;case 8:r^=1;break;}
 std::memcpy(o,&r,8);return 0;
}
#define FN(N,NAME) EXPORT uint64_t NAME(const uint8_t*p,size_t n,uint8_t*o,size_t z,uint8_t*e,size_t ez){return run(N,p,n,o,z,e,ez);}
FN(57,mf57_glm5next_pack_host)
FN(58,mf58_glm5next_adapter_host)
FN(59,mf59_glm5next_prompt_moe_host)
