#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cstddef>
#define EXP extern "C" __declspec(dllexport)
EXP int32_t blood_thread_enter(){return 0;} EXP void blood_thread_leave(){} EXP int32_t blood_last_trap_code(){return 0;}
EXP uint32_t m324_merges_parse_plan_v3_abi(){const char* m=getenv("M324_FAKE_MODE");return m&&!strcmp(m,"version")?2:3;}
EXP uint64_t m324_merges_parse_plan_v3(const uint8_t* in,size_t ni,uint8_t* out,size_t no,uint8_t*,size_t){
 if(ni<32||no<48)return 1;
 auto get=[&](size_t off){uint64_t x=0;memcpy(&x,in+off,8);return x;};
 auto put=[&](size_t off,uint64_t x){if(off+8<=no)memcpy(out+off,&x,8);};
 const char* mode=getenv("M324_FAKE_MODE");if(!mode)mode="short";
 uint64_t n=get(0),len=get(8),base=32+n*32+get(16),cap=1024;
 if(base+len>ni)return 1;while(cap<n*2)cap*=2;
 uint64_t merges=!!len;for(size_t i=0;i<len;++i)merges+=in[base+i]=='\n';
 const uint64_t lines=merges-(len&&in[base+len-1]=='\n');const uint64_t rb=48+324*8+cap*32;
 put(0,0);put(8,merges);put(16,!strcmp(mode,"short")?0:lines);put(24,!strcmp(mode,"badrank")?0:UINT64_MAX);
 put(32,!strcmp(mode,"marker")?32402:32403);put(40,3);
 // For a b, nonmember, incorrect concat, or a *different valid* canonical merge.
 put(rb,!strcmp(mode,"id")?9999:1);put(rb+8,2);put(rb+16,!strcmp(mode,"concat")?3:4);
 return 0;
}
