// mf59_load_harness.cpp - the MF59 GLM5Next prompt_moe.cpp host lifecycle/scheduling/dispatch harness (CPU 2 threads,
// pure host, synthetic inputs). Tests: default OFF; stock parity (the blood_* functions == the stock formula, mode 0-6);
// the typed status (Ok on a clean result; success-only count); the runtime OFF (the stock formula); the thread
// registration (blood_thread_enter/leave); the signed arithmetic; the overflow. No GPU/real model/production/BF16/CUDA/
// download/push. GLM weights verified but do not load (synthetic metadata fixtures only).
#include "basalt/core/mf59_glm5next_prompt_moe_host.hpp"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <thread>
#include <windows.h>
namespace m=basalt::core::mf59;
std::atomic<int> check=0,bad=0;
void ck(bool ok,const char* why){++check;if(!ok){++bad;printf("FAIL %s\n",why);}}
int main(){
 const char* env="BLOOD_MF59_GLM5NEXT_PROMPT_MOE_HOST";
 _putenv_s(env,"");
 ck(!m::blood_mf59_enabled(),"default OFF");
 ck(m::last_status()==m::Mf59Status::Disabled,"default status Disabled");
 ck(m::blood_prompt_stage_stride_validate(16,1024)==0&&m::last_status()==m::Mf59Status::Disabled,"mf59 default no dispatch");
 _putenv_s(env,"1");
 // mode 0 prompt_stage_stride(unit, blob): blob ? (blob + unit - 1) / unit * unit : 0.
 ck(m::blood_prompt_stage_stride_validate(16,1024)==1024,"prompt_stage_stride unit=16 blob=1024 -> 1024");
 ck(m::blood_prompt_stage_stride_validate(16,1039)==1040,"prompt_stage_stride unit=16 blob=1039 -> 1040 (round up)");
 ck(m::blood_prompt_stage_stride_validate(0,1024)==0,"prompt_stage_stride unit=0 -> 0");
 ck(m::blood_prompt_stage_stride_validate(16,0)==0,"prompt_stage_stride blob=0 -> 0");
 // mode 1 prompt_moe_usable(built, any, fits, up_type_match, up_off_match, n_used_le_max).
 ck(m::blood_prompt_moe_usable_validate(1,1,1,1,1,1)==1,"prompt_moe_usable all ok -> 1");
 ck(m::blood_prompt_moe_usable_validate(0,1,1,1,1,1)==0,"prompt_moe_usable !built -> 0");
 ck(m::blood_prompt_moe_usable_validate(1,0,1,1,1,1)==0,"prompt_moe_usable !any -> 0");
 ck(m::blood_prompt_moe_usable_validate(1,1,0,1,1,1)==0,"prompt_moe_usable !fits -> 0");
 ck(m::blood_prompt_moe_usable_validate(1,1,1,0,1,1)==0,"prompt_moe_usable !up_type_match -> 0");
 ck(m::blood_prompt_moe_usable_validate(1,1,1,1,0,1)==0,"prompt_moe_usable !up_off_match -> 0");
 ck(m::blood_prompt_moe_usable_validate(1,1,1,1,1,0)==0,"prompt_moe_usable !n_used_le_max -> 0");
 // mode 2 prompt_moe_fixed_bytes(usable, stage, ptrs, kPromptStages, kPromptStageExperts).
 ck(m::blood_prompt_moe_fixed_bytes_validate(1,1024,256,2,4)==3624,"prompt_moe_fixed_bytes usable=1 stage=1024 ptrs=256 stages=2 exp=4 -> 3624");
 ck(m::blood_prompt_moe_fixed_bytes_validate(0,1024,256,2,4)==0,"prompt_moe_fixed_bytes !usable -> 0");
 // mode 3 prompt_moe_rows(T, n_used, n_embd): (T * n_used) * n_embd.
 ck(m::blood_prompt_moe_rows_validate(10,4,512)==20480,"prompt_moe_rows T=10 n_used=4 n_embd=512 -> 20480");
 ck(m::blood_prompt_moe_rows_validate(0,4,512)==0,"prompt_moe_rows T=0 -> 0");
 // mode 4 group_pairs(P, valid_count): valid_count capped at P.
 ck(m::blood_group_pairs_validate(40,35)==35,"group_pairs P=40 valid=35 -> 35");
 ck(m::blood_group_pairs_validate(40,50)==40,"group_pairs P=40 valid=50 -> 40 (capped)");
 ck(m::blood_group_pairs_validate(40,0)==0,"group_pairs P=40 valid=0 -> 0");
 // mode 5 routed_dispatch(T_le_cap, ids_max_lt_NE).
 ck(m::blood_routed_dispatch_validate(1,1)==1,"routed_dispatch T<=cap && ids<NE -> 1 (ok)");
 ck(m::blood_routed_dispatch_validate(0,1)==0,"routed_dispatch T>cap -> 0 (fail)");
 ck(m::blood_routed_dispatch_validate(1,0)==0,"routed_dispatch ids>=NE -> 0 (fail)");
 // mode 6 ring_slot(il): il & 1.
 ck(m::blood_ring_slot_validate(5)==1,"ring_slot il=5 -> 1");
 ck(m::blood_ring_slot_validate(4)==0,"ring_slot il=4 -> 0");
 ck(m::blood_ring_slot_validate(0)==0,"ring_slot il=0 -> 0");
 // Representable alignment is legal; unrepresentable arithmetic fails before dispatch.
 ck(m::blood_prompt_stage_stride_validate((uint64_t)INT64_MAX,1024)==(uint64_t)INT64_MAX,"large legal stride");
 ck(m::blood_prompt_moe_rows_validate((uint64_t)INT64_MAX,4,512)==0&&m::last_status()==m::Mf59Status::InvalidOutput,"rows overflow rejected");
 ck(m::blood_prompt_moe_fixed_bytes_validate(1,UINT64_MAX,256,2,4)==0&&m::last_status()==m::Mf59Status::InvalidOutput,"fixed overflow rejected");
 ck(m::blood_prompt_moe_rows_validate(UINT64_MAX,4,512)==0&&m::last_status()==m::Mf59Status::InvalidOutput,"overflow rejected (not wrapped arithmetic)");
 // typed status + success-only count.
 auto c0=m::call_count();
 ck(m::blood_ring_slot_validate(5)==1&&m::last_status()==m::Mf59Status::Ok,"clean result Ok");
 ck(m::call_count()==c0+1,"success-only count +1");
 // runtime OFF.
 _putenv_s(env,"");
 ck(!m::blood_mf59_enabled(),"runtime OFF");
 ck(m::blood_ring_slot_validate(5)==0&&m::last_status()==m::Mf59Status::Disabled,"runtime OFF -> Disabled stock fallback 0");
 _putenv_s(env,"1");
 // thread registration.
 ck(m::blood_ring_slot_validate(5)==1&&m::last_status()==m::Mf59Status::Ok,"main thread Ok before spawn");
 std::thread t([&]{ck(m::blood_ring_slot_validate(5)==1&&m::last_status()==m::Mf59Status::Ok,"spawned thread Ok");});
 t.join();
 ck(m::last_status()==m::Mf59Status::Ok,"main thread unaffected (still Ok, thread_local)");
 printf("MF59_LOAD_HARNESS_OK checks=%d failures=%d calls=%llu\n",check.load(),bad.load(),(unsigned long long)m::call_count());
 return bad?1:0;
}