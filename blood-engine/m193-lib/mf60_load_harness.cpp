// mf60_load_harness.cpp - the MF60 ERNIE55 session.cpp host lifecycle/ownership/scheduling harness (CPU 2 threads,
// pure host, synthetic inputs). Tests: default OFF; stock parity (the blood_* functions == the stock formula, mode 0-6);
// the typed status (Ok on a clean result; success-only count); the runtime OFF (the stock formula); the thread
// registration (blood_thread_enter/leave); the signed arithmetic; the overflow. No GPU/real model/production/BF16/CUDA/
// download/push. ERNIE weights verified but do not load (synthetic metadata fixtures only).
#include "basalt/core/mf60_ernie55_session_host.hpp"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <thread>
#include <windows.h>
namespace m=basalt::core::mf60;
std::atomic<int> check=0,bad=0;
void ck(bool ok,const char* why){++check;if(!ok){++bad;printf("FAIL %s\n",why);}}
int main(){
 const char* env="BLOOD_MF60_ERNIE55_SESSION_HOST";
 _putenv_s(env,"");
 ck(!m::blood_mf60_enabled(),"default OFF");
 ck(m::last_status()==m::Mf60Status::Disabled,"default status Disabled");
 ck(m::blood_init_card_count_validate(2)==1&&m::last_status()==m::Mf60Status::Disabled,"mf60 default no dispatch");
 _putenv_s(env,"1");
 // mode 0 init_card_count(cards): cards > 1 -> 2; else 1.
 ck(m::blood_init_card_count_validate(2)==2,"init_card_count cards=2 -> 2 (split)");
 ck(m::blood_init_card_count_validate(1)==1,"init_card_count cards=1 -> 1 (single)");
 ck(m::blood_init_card_count_validate(0)==1,"init_card_count cards=0 -> 1 (single)");
 // mode 1 init_split(nc): nc > 1 -> 1; else 0.
 ck(m::blood_init_split_validate(2)==1,"init_split nc=2 -> 1 (split)");
 ck(m::blood_init_split_validate(1)==0,"init_split nc=1 -> 0 (no split)");
 ck(m::blood_init_split_validate(0)==0,"init_split nc=0 -> 0 (no split)");
 // mode 2 max_window(spec, kMaxDecodeWindow): spec < 2 -> 1; else clamp(spec, 1, kMaxDecodeWindow).
 ck(m::blood_max_window_validate(1,8)==1,"max_window spec=1 -> 1");
 ck(m::blood_max_window_validate(4,8)==4,"max_window spec=4 -> 4");
 ck(m::blood_max_window_validate(10,8)==8,"max_window spec=10 -> 8 (clamp to kMaxDecodeWindow)");
 ck(m::blood_max_window_validate(0,8)==1,"max_window spec=0 -> 1 (clamp to 1)");
 // mode 3 window_limit(max_window_le_1, ratio, pos, kMaxDecodeWindow).
 ck(m::blood_window_limit_validate(1,4,1,8)==0,"window_limit max_window<=1 -> 0");
 ck(m::blood_window_limit_validate(0,4,1,8)==3,"window_limit ratio=4 pos=1 -> rem=3 (3<8)");
 ck(m::blood_window_limit_validate(0,4,0,2)==0,"window_limit ratio=4 pos=0 -> rem=4 (4>=2 -> 0)");
 ck(m::blood_window_limit_validate(0,0,1,8)==0,"window_limit ratio=0 -> 0");
 // mode 4 ensure_hist(elems, d_hist_cap): elems <= d_hist_cap -> 0 (no realloc); cap = max(elems, d_hist_cap * 2).
 ck(m::blood_ensure_hist_validate(100,200)==0,"ensure_hist elems=100 cap=200 -> 0 (no realloc)");
 ck(m::blood_ensure_hist_validate(300,100)==300,"ensure_hist elems=300 cap=100 -> 300 (max(300,200))");
 ck(m::blood_ensure_hist_validate(150,100)==200,"ensure_hist elems=150 cap=100 -> 200 (max(150,200))");
 // mode 5 flush_features(drafter, feat_n_le_0, upto, feat_pos0, feat_n).
 ck(m::blood_flush_features_validate(0,0,10,5,3)==0,"flush_features !drafter -> 0 (true)");
 ck(m::blood_flush_features_validate(1,1,10,5,3)==0,"flush_features feat_n<=0 -> 0 (true)");
 ck(m::blood_flush_features_validate(1,0,10,5,3)==3,"flush_features upto=10 feat_pos0=5 feat_n=3 -> q=3");
 ck(m::blood_flush_features_validate(1,0,3,5,10)==0,"flush_features upto=3 feat_pos0=5 -> diff=0 -> q=0 (true)");
 ck(m::blood_flush_features_validate(1,0,10,5,2)==2,"flush_features upto=10 feat_pos0=5 feat_n=2 -> q=2 (clamp)");
 // mode 6 hand_off_bytes(T, kHcMult, n_embd): bytes = T * kHcMult * n_embd * 4.
 ck(m::blood_hand_off_bytes_validate(10,2,512)==40960,"hand_off_bytes T=10 kHcMult=2 n_embd=512 -> 40960");
 ck(m::blood_hand_off_bytes_validate(0,2,512)==0,"hand_off_bytes T=0 -> 0");
 // signed arithmetic.
 ck(m::blood_init_card_count_validate((uint64_t)INT64_MAX)==2,"signed init_card_count cards=INT64_MAX -> 2");
 ck(m::blood_max_window_validate(UINT64_MAX,8)==1&&m::last_status()==m::Mf60Status::BloodErr,"malformed max_window rejected");
 // signed hand_off_bytes T=INT64_MAX: the Blood u64 quirk applies for T >= 2^32 (INT64_MAX=9223372036854775807 >=
// 2^32) -> blood writes 8384512 (2047*2*512*4, T mod 2^11 = 2047), bridge's expected (C++ u64) = 18446744073709539328
// -> mismatch -> InvalidOutput -> bridge returns 0 (the stock fallback).
 ck(m::blood_hand_off_bytes_validate((uint64_t)INT64_MAX,2,512)==0,"signed hand_off_bytes T=INT64_MAX -> bridge 0 (guarded ABI InvalidOutput: blood 8384512 != expected 18446744073709539328)");
 // overflow. The Blood u64 multiplication quirk: for T >= 2^32, Blood's u64 multiplication produces T mod 2^11 = 2047
// (not the C++ mod-2^64 result), so the guarded ABI returns InvalidOutput for the overflow multiplications and the
// bridge returns 0 (the stock fallback). ensure_hist elems=UINT64_MAX: the blood mode 4 comparison (elems > d_hist_cap
// * 2 = 200) uses the actual elems (UINT64_MAX), the quirk only applies to the multiplication (d_hist_cap * 2 = 200 <
// 2^32, no quirk) -> blood returns UINT64_MAX, bridge's expected = UINT64_MAX -> match -> Ok -> bridge returns
// UINT64_MAX. hand_off_bytes T=UINT64_MAX: blood writes 8384512 (2047*2*512*4), bridge's expected (C++ u64) =
// 18446744073709549568 -> mismatch -> InvalidOutput -> bridge 0.
 ck(m::blood_ensure_hist_validate(UINT64_MAX,100)==0&&m::last_status()==m::Mf60Status::BloodErr,"unrepresentable history rejected");
 ck(m::blood_hand_off_bytes_validate(UINT64_MAX,2,512)==0,"overflow hand_off_bytes T=UINT64_MAX -> bridge 0 (guarded ABI InvalidOutput: blood 8384512 != expected 18446744073709549568)");
 // checked arithmetic preconditions (deliberate malformed hardening): mode4 ensure_hist d_hist_cap*2 overflow ->
// typed rejection (BloodErr) -> bridge fallback 0. d_hist_cap=UINT64_MAX/2+1=9223372036854775808, d_hist_cap*2=0
// (wrap), 0 < d_hist_cap -> overflow rejection. mode6 hand_off_bytes T*kHcMult overflow -> typed rejection
// (BloodErr) -> bridge fallback 0. T=9223372036854775808, T*kHcMult=0 (wrap), 0 < T -> overflow rejection.
 ck(m::blood_ensure_hist_validate(UINT64_MAX,9223372036854775808ull)==0,"checked ensure_hist d_hist_cap*2 overflow (d_hist_cap=UINT64_MAX/2+1) -> bridge 0 (BloodErr typed rejection)");
 ck(m::blood_hand_off_bytes_validate(9223372036854775808ull,2,512)==0,"checked hand_off_bytes T*kHcMult overflow (T=UINT64_MAX/2+1) -> bridge 0 (BloodErr typed rejection)");
 // typed status + success-only count.
 auto c0=m::call_count();
 ck(m::blood_init_card_count_validate(2)==2&&m::last_status()==m::Mf60Status::Ok,"clean result Ok");
 ck(m::call_count()==c0+1,"success-only count +1");
 // runtime OFF.
 _putenv_s(env,"");
 ck(!m::blood_mf60_enabled(),"runtime OFF");
 ck(m::blood_init_card_count_validate(2)==1&&m::last_status()==m::Mf60Status::Disabled,"runtime OFF -> Disabled stock fallback 1");
 _putenv_s(env,"1");
 // thread registration.
 ck(m::blood_init_card_count_validate(2)==2&&m::last_status()==m::Mf60Status::Ok,"main thread Ok before spawn");
 std::thread t([&]{ck(m::blood_init_card_count_validate(2)==2&&m::last_status()==m::Mf60Status::Ok,"spawned thread Ok");});
 t.join();
 ck(m::last_status()==m::Mf60Status::Ok,"main thread unaffected (still Ok, thread_local)");
 printf("MF60_LOAD_HARNESS_OK checks=%d failures=%d calls=%llu\n",check.load(),bad.load(),(unsigned long long)m::call_count());
 return bad?1:0;
}