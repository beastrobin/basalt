#include <windows.h>
#include <cstdint>
#include <cstddef>
#include <cstring>
using Fn=uint64_t(*)(const uint8_t*,size_t,uint8_t*,size_t,uint8_t*,size_t);
static HMODULE real(){static HMODULE h=LoadLibraryExW(L"tokenizer_real.dll",nullptr,LOAD_LIBRARY_SEARCH_APPLICATION_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);return h;}
static bool f(const char* s){char b[64]{};GetEnvironmentVariableA("TOKENIZER_V2_FAULT",b,sizeof b);return !strcmp(b,s);}
static uint64_t rd(const uint8_t* b,size_t o){uint64_t v;memcpy(&v,b+o,8);return v;}
static void wr(uint8_t* b,size_t o,uint64_t v){memcpy(b+o,&v,8);}
extern "C" __declspec(dllexport) int32_t blood_thread_enter(){return f("thread")?1:reinterpret_cast<int32_t(*)()>(GetProcAddress(real(),"blood_thread_enter"))();}
extern "C" __declspec(dllexport) void blood_thread_leave(){reinterpret_cast<void(*)()>(GetProcAddress(real(),"blood_thread_leave"))();}
extern "C" __declspec(dllexport) int32_t blood_last_trap_code(){return f("trap")?1:reinterpret_cast<int32_t(*)()>(GetProcAddress(real(),"blood_last_trap_code"))();}
extern "C" __declspec(dllexport) uint64_t m316_merge_table_plan_v2(const uint8_t* in,size_t ni,uint8_t* out,size_t no,uint8_t* err,size_t ne){
 if(f("rc"))return 1;if(f("native"))RaiseException(0xe0000316,0,0,nullptr);
 auto rc=reinterpret_cast<Fn>(GetProcAddress(real(),"m316_merge_table_plan_v2"))(in,ni,out,no,err,ne);if(rc)return rc;
 const auto cap=rd(out,8);const size_t base=32+size_t(cap)*8;
 if(f("316cap"))wr(out,8,UINT64_MAX);
 if(f("316mask"))wr(out,16,0);
 if(f("316marker"))wr(out,24,31602);
 if(rd(in,8)>0){
  if(f("316slot"))wr(out,base,cap);
  if(f("316key"))wr(out,base+8,UINT64_MAX);
  if(f("316rank"))wr(out,base+16,1);
  if(f("316result"))wr(out,base+24,UINT64_MAX);
 }
 // For empty rank plans, force a bad marker for per-rank injection modes.
 if(rd(in,8)==0&&(f("316slot")||f("316key")||f("316rank")||f("316result")))wr(out,24,0);
 return 0;
}
extern "C" __declspec(dllexport) uint64_t m317_vocab_unspell_v2(const uint8_t* in,size_t ni,uint8_t* out,size_t no,uint8_t* err,size_t ne){
 if(f("rc"))return 1;if(f("native"))RaiseException(0xe0000317,0,0,nullptr);
 auto rc=reinterpret_cast<Fn>(GetProcAddress(real(),"m317_vocab_unspell_v2"))(in,ni,out,no,err,ne);if(rc)return rc;
 if(f("317count"))wr(out,8,UINT64_MAX);
 if(f("317max"))wr(out,16,UINT64_MAX);
 if(f("317marker"))wr(out,24,31702);
 if(rd(in,0)>0){
  if(f("317off"))wr(out,32,UINT64_MAX);
  if(f("317len"))wr(out,40,UINT64_MAX);
  if(f("317pure"))wr(out,48,rd(out,48)^1);
  if(f("317special"))wr(out,56,rd(out,56)^1);
  if(f("317raw")&&rd(out,40))out[32+size_t(rd(in,0))*32]^=1;
 }
 return 0;
}
