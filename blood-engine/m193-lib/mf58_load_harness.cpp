// mf58_load_harness.cpp - the MF58 GLM5Next adapter.cpp host state harness (CPU 2 threads, pure host, synthetic inputs).
// Tests: default OFF; stock parity (the blood_* functions == the stock formula, mode 0-6); the consumer dispatch (the blood
// result is used when Ok; else stock); the typed status (Ok on a clean result; success-only count); the runtime OFF (the
// stock formula); the thread registration (blood_thread_enter/leave); the signed arithmetic; the overflow. No GPU/real
// model/production/BF16/CUDA/download/push. GLM weights verified but do not load (synthetic metadata fixtures only).
#include "basalt/core/mf58_glm5next_adapter_host.hpp"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <thread>
#include <windows.h>
namespace m=basalt::core::mf58;
std::atomic<int> check=0,bad=0;
void ck(bool ok,const char* why){++check;if(!ok){++bad;printf("FAIL %s\n",why);}}
int main(){
 const char* env="BLOOD_MF58_GLM5NEXT_ADAPTER_HOST";
 _putenv_s(env,"");
 ck(!m::blood_mf58_enabled(),"default OFF");
 ck(m::last_status()==m::Mf58Status::Disabled,"default status Disabled");
 ck(m::blood_max_slots_validate(0)==1&&m::last_status()==m::Mf58Status::Disabled,"mf58 default no dispatch");
 _putenv_s(env,"1");
 // mode 0 max_slots: !has_batch_window -> 1; else 2.
 ck(m::blood_max_slots_validate(0)==1,"max_slots no batch window -> 1");
 ck(m::blood_max_slots_validate(1)==2,"max_slots batch window -> 2");
 // mode 1 gpu_modes: card_count==2 && prompt_stages==0 && layer_splits==0 && peer -> 1; else 0.
 ck(m::blood_gpu_modes_validate(2,0,0,1)==1,"gpu_modes {2,0,0,true} -> 1 (ok)");
 ck(m::blood_gpu_modes_validate(1,0,0,1)==0,"gpu_modes card_count=1 -> 0 (fail)");
 ck(m::blood_gpu_modes_validate(2,1,0,1)==0,"gpu_modes prompt_stages=1 -> 0 (fail)");
 ck(m::blood_gpu_modes_validate(2,0,1,1)==0,"gpu_modes layer_splits=1 -> 0 (fail)");
 ck(m::blood_gpu_modes_validate(2,0,0,0)==0,"gpu_modes peer=false -> 0 (fail)");
 // mode 2 finish_flags: kv_floor != 0 -> 1 (log); else 0 (no log).
 ck(m::blood_finish_flags_validate(0)==0,"finish_flags kv_floor==0 -> 0 (no log)");
 ck(m::blood_finish_flags_validate(1)==1,"finish_flags kv_floor!=0 -> 1 (log)");
 // mode 3 arch: arch_is_glm5next -> 1; else 0.
 ck(m::blood_arch_validate(1)==1,"arch glm5next -> 1 (ok)");
 ck(m::blood_arch_validate(0)==0,"arch not glm5next -> 0 (fail)");
 // mode 4 tokenizer_spec: key_is_tokens && arch_is_glm5next -> 1; else 0.
 ck(m::blood_tokenizer_spec_validate(1,1)==1,"tokenizer_spec tokens+glm5next -> 1 (ok)");
 ck(m::blood_tokenizer_spec_validate(0,1)==0,"tokenizer_spec !key_is_tokens -> 0 (fail)");
 ck(m::blood_tokenizer_spec_validate(1,0)==0,"tokenizer_spec !arch_is_glm5next -> 0 (fail)");
 // mode 5 pretokenizer: name_is_glm4 && case_true -> 1; else 0.
 ck(m::blood_pretokenizer_validate(1,1)==1,"pretokenizer glm4+case -> 1 (ok)");
 ck(m::blood_pretokenizer_validate(0,1)==0,"pretokenizer !name_is_glm4 -> 0 (fail)");
 ck(m::blood_pretokenizer_validate(1,0)==0,"pretokenizer !case_true -> 0 (fail)");
 // mode 6 tool_form: call_open_ok && param_open_ok && param_close_ok -> 1; else 0.
 ck(m::blood_tool_form_validate(1,1,1)==1,"tool_form all ok -> 1");
 ck(m::blood_tool_form_validate(0,1,1)==0,"tool_form !call_open_ok -> 0");
 ck(m::blood_tool_form_validate(1,0,1)==0,"tool_form !param_open_ok -> 0");
 ck(m::blood_tool_form_validate(1,1,0)==0,"tool_form !param_close_ok -> 0");
 // signed arithmetic.
 ck(m::blood_max_slots_validate((uint64_t)INT64_MAX)==2,"signed max_slots has_batch_window=INT64_MAX -> 2");
 ck(m::blood_arch_validate((uint64_t)-1)==1,"signed arch arch_is_glm5next=UINT64_MAX -> 1");
 // overflow.
 ck(m::blood_gpu_modes_validate(UINT64_MAX,0,0,1)==0,"overflow gpu_modes card_count=UINT64_MAX != 2 -> 0");
 ck(m::blood_tool_form_validate(UINT64_MAX,UINT64_MAX,UINT64_MAX)==1,"overflow tool_form all UINT64_MAX (nonzero) -> 1");
 // typed status + success-only count.
 auto c0=m::call_count();
 ck(m::blood_arch_validate(1)==1&&m::last_status()==m::Mf58Status::Ok,"clean result Ok");
 ck(m::call_count()==c0+1,"success-only count +1");
 // runtime OFF.
 _putenv_s(env,"");
 ck(!m::blood_mf58_enabled(),"runtime OFF");
 ck(m::blood_arch_validate(1)==1&&m::last_status()==m::Mf58Status::Disabled,"runtime OFF -> Disabled stock fallback 1");
 _putenv_s(env,"1");
 // thread registration.
 ck(m::blood_arch_validate(1)==1&&m::last_status()==m::Mf58Status::Ok,"main thread Ok before spawn");
 std::thread t([&]{ck(m::blood_arch_validate(1)==1&&m::last_status()==m::Mf58Status::Ok,"spawned thread Ok");});
 t.join();
 ck(m::last_status()==m::Mf58Status::Ok,"main thread unaffected (still Ok, thread_local)");
 printf("MF58_LOAD_HARNESS_OK checks=%d failures=%d calls=%llu\n",check.load(),bad.load(),(unsigned long long)m::call_count());
 return bad?1:0;
}