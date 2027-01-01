
#include "core/loader_task_acquire.hpp"
#include <atomic>
#include <thread>
#include <vector>
#include <cstdlib>
#include <cstdio>
#include <cstring>
using namespace basalt::core;
static std::vector<size_t> seq(bool on,int wi){
 _putenv_s("BLOOD_M323_LOADER_TASK_DISPATCH",on?"1":"");
 std::atomic<size_t> next{0},ram{10};
 std::vector<size_t> out;
 while(true){
  auto i=loader_task_acquire::take(wi,6,3,10,14,true,20,next,ram);
  if(i>=20)break;out.push_back(i);
 }
 return out;
}
int main(int argc,char**argv){
 if(argc!=2)return 2;
 const char* mode=argv[1];
 _putenv_s("M323_TEST_FAULT",mode);
 m323::Status expected=m323::Status::BadPlan;
 if(!strcmp(mode,"missing"))expected=m323::Status::DllFail;
 else if(!strcmp(mode,"thread"))expected=m323::Status::ThreadFail;
 else if(!strcmp(mode,"rc"))expected=m323::Status::BloodErr;
 else if(!strcmp(mode,"unsupported"))expected=m323::Status::Unsupported;
 else if(!strcmp(mode,"native_trap")||!strcmp(mode,"runtime_trap"))expected=m323::Status::Trap;
 else if(!strcmp(mode,"ok"))expected=m323::Status::Ok;
 bool good=expected==m323::Status::Ok;
 const auto before=m323::m323_calls();
 for(int wi=0;wi<6;wi++){
  auto a=seq(false,wi),b=seq(true,wi);
  if(a!=b||m323::last_status()!=expected)return 1;
 }
 if((m323::m323_calls()>before)!=good)return 1;
 // Genuine shared acquisition with injected bridge refusal under contention.
 for(int r=0;r<5;r++){
  std::atomic<size_t> next{0},ram{64};
  std::vector<std::vector<size_t>> got(12);std::vector<std::thread> th;
  for(int w=0;w<12;w++)th.emplace_back([&,w]{
   while(true){auto i=loader_task_acquire::take(w,12,3,64,72,true,272,next,ram);
    if(i>=272)break;got[w].push_back(i);}
  });
  for(auto& t:th)t.join();
  std::vector<int> count(272);
  for(auto& g:got)for(auto i:g)++count[i];
  for(auto n:count)if(n!=1)return 1;
 }
 if((m323::m323_calls()>before)!=good)return 1;
 std::printf("M323_FAULT_OK %s status=%d contended=5 exact fallback sequences\n",mode,(int)expected);
 return 0;
}

