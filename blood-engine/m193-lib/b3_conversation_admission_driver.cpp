#include "basalt/core/b3_conversation_policy.hpp"
#include "basalt/core/conversation_memory.hpp"
#include <cstdio>
int main(){
 using namespace basalt::core;
 int bad=0;auto ck=[&](Admission a,AdmitCheck x,uint64_t available,uint64_t need,uint64_t floor,uint64_t guard){
  if(a.check!=x||a.available!=available||a.need!=need||a.floor!=floor||a.guard_floor!=guard)++bad;};
 ck(conversation_admission(true,20,{},10,20),AdmitCheck::NoTelemetry,0,10,20,20);
 ck(conversation_admission(false,20,10,10,20),AdmitCheck::BelowGuard,10,10,20,20);
 ck(conversation_admission(true,20,100,40,60),AdmitCheck::Admitted,100,40,60,20);
 ck(conversation_admission(true,20,99,40,60),AdmitCheck::Short,99,40,60,20);
 ck(conversation_admission(true,20,UINT64_MAX,UINT64_MAX,1),AdmitCheck::Short,UINT64_MAX,UINT64_MAX,1,20);
 ck(conversation_admission(true,20,0,0,0),AdmitCheck::Admitted,0,0,0,20);
 std::printf("B3 actual admission checks=6 bad=%d calls=%llu\n",bad,(unsigned long long)b3conv::calls());return bad!=0;
}
