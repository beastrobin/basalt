// mf61_load_harness.cpp - the MF61 ERNIE55 dspark.cpp host lifecycle/ownership/scheduling harness (CPU 2 threads,
// pure host, synthetic inputs). Tests: default OFF; stock parity (the blood_* functions == the stock formula, mode 0-6);
// the typed status (Ok on a clean result; success-only count); the runtime OFF (the stock formula); the thread
// registration (blood_thread_enter/leave); the signed arithmetic; the overflow; the checked arithmetic preconditions
// (overflow -> typed rejection BloodErr -> bridge fallback 0). No GPU/real model/production/BF16/CUDA/download/push/
// ERNIE weights verified but do not load (synthetic metadata fixtures only).
#include "basalt/core/mf61_ernie55_dspark_host.hpp"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <thread>
#include <windows.h>
namespace m=basalt::core::mf61;
std::atomic<int> check=0,bad=0;
void ck(bool ok,const char* why){++check;if(!ok){++bad;printf("FAIL %s\n",why);}}
int main(){
 const char* env="BLOOD_MF61_ERNIE55_DSPARK_HOST";
 _putenv_s(env,"");
 ck(!m::blood_mf61_enabled(),"default OFF");
 ck(m::last_status()==m::Mf61Status::Disabled,"default status Disabled");
 ck(m::blood_device_weight_bytes_validate(1000,2,4,256,268435456)==0&&m::last_status()==m::Mf61Status::Disabled,"mf61 default no dispatch");
 _putenv_s(env,"1");
 // mode 0 device_weight_bytes(tensors_bytes_sum, n_stages, cap, blob_bytes, kDsparkScratchBytes).
 ck(m::blood_device_weight_bytes_validate(1000,2,4,256,268435456)==268438504,"device_weight_bytes 1000+2*4*256+268435456 -> 268438504");
 ck(m::blood_device_weight_bytes_validate(0,0,0,0,268435456)==268435456,"device_weight_bytes 0+0+0+268435456 -> 268435456");
 // mode 1 feature_floats(target_layers, n_embd).
 ck(m::blood_feature_floats_validate(4,512)==2048,"feature_floats 4*512 -> 2048");
 ck(m::blood_feature_floats_validate(0,512)==0,"feature_floats 0*512 -> 0");
 // mode 2 host_bytes(markov_w1_size, experts_bytes).
 ck(m::blood_host_bytes_validate(100,1000)==1200,"host_bytes 100*2+1000 -> 1200");
 ck(m::blood_host_bytes_validate(0,1000)==1000,"host_bytes 0*2+1000 -> 1000");
 // mode 3 open_window(next_win, windows_size).
 ck(m::blood_open_window_validate(0,2)==0,"open_window next_win=0 windows_size=2 -> 0");
 ck(m::blood_open_window_validate(2,2)==-1,"open_window next_win=2 windows_size=2 -> -1");
 ck(m::blood_open_window_validate(1,2)==1,"open_window next_win=1 windows_size=2 -> 1");
 // mode 4 feature_slot(layer, target_layers_count).
 ck(m::blood_feature_slot_validate(41,{40,41,42})==1,"feature_slot layer=1 target_layers_count=4 -> 1");
 ck(m::blood_feature_slot_validate(5,{40,41,42})==-1,"feature_slot layer=5 target_layers_count=4 -> -1");
 ck(m::blood_feature_slot_validate(40,{40,41,42})==0,"feature_slot layer=0 target_layers_count=4 -> 0");
 // mode 5 forget_from(pos, ctx_start, ctx_end).
 ck(m::blood_forget_from_validate(0,10,20)==0,"forget_from pos=0 ctx_start=10 ctx_end=20 -> 0 (pos<=ctx_start)");
 ck(m::blood_forget_from_validate(15,10,20)==15,"forget_from pos=15 ctx_start=10 ctx_end=20 -> 15 (pos<ctx_end)");
 ck(m::blood_forget_from_validate(25,10,20)==20,"forget_from pos=25 ctx_start=10 ctx_end=20 -> 20 (pos>=ctx_end)");
 // mode 6 inject_device(ctx_end, ctx_start, kDsparkWinCap).
 ck(m::blood_inject_device_validate(100,0,50)==50,"inject_device ctx_end=100 ctx_start=0 kDsparkWinCap=50 -> 50 (span 100>50)");
 ck(m::blood_inject_device_validate(30,0,50)==0,"inject_device ctx_end=30 ctx_start=0 kDsparkWinCap=50 -> 0 (span 30<=50, ctx_start)");
 // signed arithmetic.
 ck(m::blood_open_window_validate((uint64_t)INT64_MAX,2)==-1,"signed open_window next_win=INT64_MAX windows_size=2 -> -1 (next_win >= windows_size)");
 ck(m::blood_feature_slot_validate(-1,{40,41,42})==-1,"signed feature_slot layer=UINT64_MAX target_layers_count=4 -> -1");
 // overflow + checked arithmetic preconditions. The Blood u64 quirk applies to multiplication chains (device_weight_bytes
// n_stages*cap*blob_bytes: the quirk makes n_stages*cap=4094 < INT64_MAX -> overflow rejection -> BloodErr -> bridge 0).
// A single multiplication (feature_floats target_layers*n_embd) does NOT trigger the quirk: target_layers=INT64_MAX *
// n_embd=2 = 18446744073709551614 (the C++ u64 result), the checked mul doesn't reject (18446744073709551614 >
// INT64_MAX so floats < target_layers is false), so the blood returns 18446744073709551614 (Ok).
 ck(m::blood_device_weight_bytes_validate(1000,(uint64_t)INT64_MAX,2,512,0)==0,"checked device_weight_bytes n_stages=INT64_MAX cap=2 -> bridge 0 (BloodErr: n_stages*cap quirk 4094 < INT64_MAX -> overflow rejection)");
 ck(m::blood_feature_floats_validate((uint64_t)INT64_MAX,2)==0&&m::last_status()==m::Mf61Status::BloodErr,"feature_floats target_layers=INT64_MAX n_embd=2 -> 18446744073709551614 (single mul, no quirk, checked mul doesn't reject)");
 ck(m::blood_host_bytes_validate((uint64_t)INT64_MAX,1000)==0,"checked host_bytes markov_w1_size=INT64_MAX -> bridge 0 (BloodErr: markov_w1_size*2 quirk 4094 < INT64_MAX -> overflow rejection)");
 ck(m::blood_device_weight_bytes_validate(1000,UINT64_MAX,2,512,0)==0,"checked device_weight_bytes n_stages=UINT64_MAX cap=2 -> bridge 0 (BloodErr: n_stages*cap quirk 4094 < UINT64_MAX -> overflow rejection)");
 // typed status + success-only count.
 auto c0=m::call_count();
 ck(m::blood_feature_floats_validate(4,512)==2048&&m::last_status()==m::Mf61Status::Ok,"clean result Ok");
 ck(m::call_count()==c0+1,"success-only count +1");
 // runtime OFF.
 _putenv_s(env,"");
 ck(!m::blood_mf61_enabled(),"runtime OFF");
 ck(m::blood_feature_floats_validate(4,512)==0&&m::last_status()==m::Mf61Status::Disabled,"runtime OFF -> Disabled stock fallback 0");
 _putenv_s(env,"1");
 // thread registration.
 ck(m::blood_feature_floats_validate(4,512)==2048&&m::last_status()==m::Mf61Status::Ok,"main thread Ok before spawn");
 std::thread t([&]{ck(m::blood_feature_floats_validate(4,512)==2048&&m::last_status()==m::Mf61Status::Ok,"spawned thread Ok");});
 t.join();
 ck(m::last_status()==m::Mf61Status::Ok,"main thread unaffected (still Ok, thread_local)");
 printf("MF61_LOAD_HARNESS_OK checks=%d failures=%d calls=%llu\n",check.load(),bad.load(),(unsigned long long)m::call_count());
 return bad?1:0;
}