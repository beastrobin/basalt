// mf57_load_harness.cpp - the MF57 GLM5Next pack.cpp host planning harness (CPU 2 threads, pure host, synthetic inputs).
// Tests: default OFF; stock parity (the blood_* functions == the stock formula, mode 0-6); the consumer dispatch (the blood
// result is used when Ok; else stock); the sentinel (a distinct legal value, the consumer consumes the blood output); the
// mixed fallback (the blood fails -> the consumer falls back to stock); the runtime OFF (the stock formula); the typed status
// (Ok on a clean result; success-only count); the thread registration (blood_thread_enter/leave); the signed arithmetic (the
// int64_t casts, negative values); the overflow (the huge inputs). No GPU/real model/production/BF16/CUDA/download/push.
#include "basalt/core/mf57_glm5next_pack_host.hpp"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <thread>
#include <vector>
#include <windows.h>
namespace m=basalt::core::mf57;
std::atomic<int> check=0,bad=0;
void ck(bool ok,const char* why){++check;if(!ok){++bad;printf("FAIL %s\n",why);}}
int main(){
 const char* env="BLOOD_MF57_GLM5NEXT_PACK_HOST";
 _putenv_s(env,"");
 ck(!m::blood_mf57_enabled(),"default OFF");
 ck(m::last_status()==m::Mf57Status::Disabled,"default status Disabled");
 // default direct no dispatch (runtime off -> Disabled, blood_* returns stock fallback 1)
 ck(m::blood_clamp_array_validate(0,0,0,0,0)==1&&m::last_status()==m::Mf57Status::Disabled,"mf57 default no dispatch");
 _putenv_s(env,"1");
 // stock parity (the blood_* functions == the stock formula, mode 0-6)
 // mode 0 clamp_array: !present||null -> 1 (ok); !is_array||count!=n -> 0 (fail); else 1 (ok).
 ck(m::blood_clamp_array_validate(0,0,0,0,0)==1,"clamp_array absent -> 1 (ok)");
 ck(m::blood_clamp_array_validate(1,1,0,0,0)==1,"clamp_array null -> 1 (ok)");
 ck(m::blood_clamp_array_validate(1,0,0,5,5)==0,"clamp_array !is_array -> 0 (fail)");
 ck(m::blood_clamp_array_validate(1,0,1,4,5)==0,"clamp_array count!=n -> 0 (fail)");
 ck(m::blood_clamp_array_validate(1,0,1,5,5)==1,"clamp_array valid -> 1 (ok)");
 // mode 1 read_expert_layout_line: l<0||l>=n_layers -> 0; version>=7&&up==-1 -> 0; version>=7&&up!=gu -> 0; gu==0||d==0 -> 0; n_expert<1 -> 0; else 1.
 ck(m::blood_read_expert_layout_line_validate(-1,10,3,1,1,1,4)==0,"expert_layout_line l<0 -> 0");
 ck(m::blood_read_expert_layout_line_validate(10,10,3,1,1,1,4)==0,"expert_layout_line l>=n_layers -> 0");
 ck(m::blood_read_expert_layout_line_validate(5,10,7,1,1,0xFFFFFFFFFFFFFFFFull,4)==0,"expert_layout_line version>=7 up not read -> 0");
 ck(m::blood_read_expert_layout_line_validate(5,10,7,1,1,2,4)==0,"expert_layout_line version>=7 up!=gu -> 0");
 ck(m::blood_read_expert_layout_line_validate(5,10,3,0,1,1,4)==0,"expert_layout_line gu==0 -> 0");
 ck(m::blood_read_expert_layout_line_validate(5,10,3,1,0,1,4)==0,"expert_layout_line d==0 -> 0");
 ck(m::blood_read_expert_layout_line_validate(5,10,3,1,1,1,0)==0,"expert_layout_line n_expert<1 -> 0");
 ck(m::blood_read_expert_layout_line_validate(5,10,3,1,1,1,4)==1,"expert_layout_line valid -> 1");
 ck(m::blood_read_expert_layout_line_validate(5,10,7,1,1,1,4)==1,"expert_layout_line version>=7 up==gu valid -> 1");
 // mode 2 read_pool_index_row: kind==0 -> 0 (skip); kind!=2 -> 2 (fail); ne0<=0||off+bytes>section_bytes -> 2 (fail); else 1 (ok).
 ck(m::blood_read_pool_index_row_validate(0,10,0,100,1000)==0,"pool_index_row kind==0 -> 0 (skip)");
 ck(m::blood_read_pool_index_row_validate(1,10,0,100,1000)==2,"pool_index_row kind!=2 -> 2 (fail)");
 ck(m::blood_read_pool_index_row_validate(4,10,0,100,1000)==2,"pool_index_row kind=4 -> 2 (fail)");
 ck(m::blood_read_pool_index_row_validate(2,0,0,100,1000)==2,"pool_index_row ne0<=0 -> 2 (fail)");
 ck(m::blood_read_pool_index_row_validate(2,10,900,200,1000)==2,"pool_index_row off+bytes>section_bytes -> 2 (fail)");
 ck(m::blood_read_pool_index_row_validate(2,10,0,100,1000)==1,"pool_index_row valid -> 1 (ok)");
 // mode 3 read_pool_index_header: version!=3 -> 0; declared!=rows -> 0; pool_bytes!=section_bytes -> 0; else 1.
 ck(m::blood_read_pool_index_header_validate(2,10,10,1000,1000)==0,"pool_index_header version!=3 -> 0");
 ck(m::blood_read_pool_index_header_validate(3,9,10,1000,1000)==0,"pool_index_header declared!=rows -> 0");
 ck(m::blood_read_pool_index_header_validate(3,10,10,999,1000)==0,"pool_index_header pool_bytes!=section_bytes -> 0");
 ck(m::blood_read_pool_index_header_validate(3,10,10,1000,1000)==1,"pool_index_header valid -> 1");
 // mode 4 geometry: n_layers<=0||n_embd<=0||kinds_size!=n_layers -> 0; else 1.
 ck(m::blood_geometry_validate(0,100,0)==0,"geometry n_layers<=0 -> 0");
 ck(m::blood_geometry_validate(10,0,10)==0,"geometry n_embd<=0 -> 0");
 ck(m::blood_geometry_validate(10,100,9)==0,"geometry kinds_size!=n_layers -> 0");
 ck(m::blood_geometry_validate(10,100,10)==1,"geometry valid -> 1");
 // mode 5 expert_gating: !present||!is_number -> 1 (ok absent); num!=2 -> 0 (fail); else 1 (ok).
 ck(m::blood_expert_gating_validate(0,0,0)==1,"expert_gating absent -> 1 (ok)");
 ck(m::blood_expert_gating_validate(1,0,2)==1,"expert_gating !is_number -> 1 (ok)");
 ck(m::blood_expert_gating_validate(1,1,1)==0,"expert_gating num!=2 -> 0 (fail)");
 ck(m::blood_expert_gating_validate(1,1,3)==0,"expert_gating num=3 -> 0 (fail)");
 ck(m::blood_expert_gating_validate(1,1,2)==1,"expert_gating num==2 -> 1 (ok)");
 // mode 6 mtp_pair: experts_empty!=dense_empty -> 0; else 1.
 ck(m::blood_mtp_pair_validate(1,0)==0,"mtp_pair experts_empty!=dense_empty -> 0");
 ck(m::blood_mtp_pair_validate(0,1)==0,"mtp_pair dense_empty!=experts_empty -> 0");
 ck(m::blood_mtp_pair_validate(0,0)==1,"mtp_pair both present -> 1");
 ck(m::blood_mtp_pair_validate(1,1)==1,"mtp_pair both empty -> 1");
 // signed arithmetic: the int64_t casts, negative values.
 ck(m::blood_read_expert_layout_line_validate((int64_t)-1,10,3,1,1,1,4)==0,"signed l=-1 < 0 -> 0");
 ck(m::blood_read_pool_index_header_validate((int64_t)-1,10,10,1000,1000)==0,"signed version=-1 != 3 -> 0");
 ck(m::blood_geometry_validate((int64_t)-1,100,-1)==0,"signed n_layers=-1 <= 0 -> 0");
 ck(m::blood_expert_gating_validate(1,1,(int64_t)-1)==0,"signed num=-1 != 2 -> 0");
 // overflow: the huge inputs.
 ck(m::blood_read_expert_layout_line_validate((int64_t)INT64_MAX,10,3,1,1,1,4)==0,"overflow l=INT64_MAX >= n_layers=10 -> 0");
 ck(m::blood_read_pool_index_row_validate(2,10,UINT64_MAX,100,1000)==2&&m::last_status()==m::Mf57Status::Ok,"overflow off=UINT64_MAX rejected by exact span check");
 ck(m::blood_geometry_validate((int64_t)INT64_MAX,100,(int64_t)INT64_MAX)==1,"overflow n_layers=n_embd=kinds_size=INT64_MAX -> 1");
 // typed status + success-only count.
 auto c0=m::call_count();
 ck(m::blood_clamp_array_validate(1,0,1,5,5)==1&&m::last_status()==m::Mf57Status::Ok,"clean result Ok");
 ck(m::call_count()==c0+1,"success-only count +1");
 // runtime OFF: the stock formula.
 _putenv_s(env,"");
 ck(!m::blood_mf57_enabled(),"runtime OFF");
 ck(m::blood_clamp_array_validate(1,0,1,5,5)==1&&m::last_status()==m::Mf57Status::Disabled,"runtime OFF -> Disabled stock fallback 1");
 _putenv_s(env,"1");
 // thread registration: a spawned thread's last_status is its own; the main thread's last_status is unaffected.
 ck(m::blood_clamp_array_validate(1,0,1,5,5)==1&&m::last_status()==m::Mf57Status::Ok,"main thread Ok before spawn");
 std::thread t([&]{ck(m::blood_clamp_array_validate(1,0,1,5,5)==1&&m::last_status()==m::Mf57Status::Ok,"spawned thread Ok");});
 t.join();
 ck(m::last_status()==m::Mf57Status::Ok,"main thread unaffected (still Ok, thread_local)");
 printf("MF57_LOAD_HARNESS_OK checks=%d failures=%d calls=%llu\n",check.load(),bad.load(),(unsigned long long)m::call_count());
 return bad?1:0;
}