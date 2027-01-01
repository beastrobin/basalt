// Exact extracted production host consumers; device operations are explicit
// CPU dependency fixtures, never actual allocation/model/GPU.
#include "basalt/core/mf60_61_host_checks.hpp"
#include "basalt/core/mf60_ernie55_session_host.hpp"
#include "basalt/core/mf61_ernie55_dspark_host.hpp"
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
#include <memory>
namespace core=basalt::core;
using namespace std;
constexpr int kTypeF32=0,kHcMult=2,kDsparkWinCap=256,kDsparkWindow=128,kMaxDecodeWindow=8;
struct Tensor {int type;uint64_t bytes;};
struct DsparkPack {int n_expert=512,n_stages=3;uint64_t blob_bytes=0;map<string,Tensor> tensors;vector<int> target_layers;};
struct Pack {DsparkPack dspark;};
struct Geometry {int n_embd=512;};
struct Window {int64_t ctx_start=0,ctx_end=0;};
static int controlled_device_calls=0, alloc_calls=0,free_calls=0;
static uint64_t allocated_bytes=0,handoff_observed=0;static bool allocation_fail=false;
static int32_t dummy_mem[4];static float dummy_features[4];
static int cudaMalloc(int32_t** p,size_t n){++alloc_calls;allocated_bytes=n;if(allocation_fail)return 1;*p=dummy_mem;return 0;}
static bool ck(int rc,const char*,string& err){if(rc){err="controlled allocation failure";return false;}return true;}
static void dfree(int32_t*& p){if(p)++free_calls;p=nullptr;}
struct ErnieDsparkDrafter {
    struct Impl {vector<Window> windows{Window{},Window{}};int next_win=0;DsparkPack dp;Geometry g;
        vector<uint16_t> markov_w1;uint64_t experts_bytes=0,host_accounted=0;int pending_w=-1,pending_n_gen=0;};
    unique_ptr<Impl> p_=make_unique<Impl>();
    static bool device_weight_bytes(const Pack&,int,uint64_t&);
    int open_window();int feature_slot(int)const; int feature_floats()const;uint64_t host_bytes()const;
    void forget_from(int,int64_t);void reset(int);bool inject_device(int,int64_t,int,const float*,void*,string&);
};
struct Model {struct Flags {int spec=4;} flag;const Flags& flags()const{return flag;}int head_card()const{return 0;}};
struct ErnieSession {
    Model m_;Geometry g_;int ratio=4;int hca_ratio()const{return ratio;}
    ErnieDsparkDrafter* drafter_=nullptr;int feat_n_=0,dwin_=0;int64_t feat_pos0_=0;
    float* d_feat_=dummy_features;void* stream_=nullptr;size_t d_hist_cap_=0;int32_t* d_hist_=nullptr;
    struct ToCard {ToCard(ErnieSession&,int){}};
    int max_window()const;int window_limit(int64_t)const;bool ensure_hist(size_t,string&);bool flush_features(int64_t,string&);bool hand_off(int,string&);
};
#include "mf60_61_consumer.inc"
static int total=0,failures=0;
static void test(bool ok,const char* name){++total;if(!ok){++failures;printf("FAIL %s\n",name);}}
int main(int argc,char** argv){
    string mode=argc>1?argv[1]:"real";bool real=mode=="real";
    _putenv_s("BLOOD_MF60_ERNIE55_SESSION_HOST","1");_putenv_s("BLOOD_MF61_ERNIE55_DSPARK_HOST","1");
    auto c60=core::mf60::call_count(),c61=core::mf61::call_count();
    ErnieDsparkDrafter d;d.p_->dp.target_layers={40,41,42};
    test(d.feature_slot(40)==0,"actual target40 slot0");test(d.feature_slot(41)==1,"actual target41 slot1");test(d.feature_slot(42)==2,"actual target42 slot2");test(d.feature_slot(0)==-1,"non-target0 no slot");
    for(int l=-3;l<47;++l)test(d.feature_slot(l)==(l>=40&&l<=42?l-40:-1),"ordered target actual consumer");
    d.p_->dp.target_layers={42,40,42,41};test(d.feature_slot(42)==0,"duplicate first target wins");test(d.feature_slot(40)==1,"unsorted mapping");test(d.feature_slot(41)==3,"unsorted tail");
    d.p_->dp.target_layers={40,41,42};test(d.feature_floats()==1536,"actual feature dimensions");d.p_->g.n_embd=INT_MAX;test(d.feature_floats()==-1,"feature int narrowing refused");d.p_->g.n_embd=512;
    test(d.open_window()==0&&d.p_->next_win==1,"actual open once");test(d.open_window()==1&&d.p_->next_win==2,"second open once");test(d.open_window()==-1&&d.p_->next_win==2,"exhausted no side effect");
    d.p_->windows[0]={10,20};d.forget_from(0,15);test(d.p_->windows[0].ctx_start==10&&d.p_->windows[0].ctx_end==15,"partial forget");d.forget_from(0,25);test(d.p_->windows[0].ctx_end==15,"future forget unchanged");d.forget_from(0,5);test(d.p_->windows[0].ctx_start==5&&d.p_->windows[0].ctx_end==5,"rewind updates both");
    d.p_->pending_w=0;d.p_->pending_n_gen=4;d.reset(0);test(d.p_->pending_w==-1&&d.p_->pending_n_gen==0&&d.p_->windows[0].ctx_end==0,"reset pending ownership");
    string err;int calls=controlled_device_calls;
    test(!d.inject_device(0,INT64_MAX,1,dummy_features,nullptr,err)&&controlled_device_calls==calls,"bad pos before device");
    test(!d.inject_device(0,0,kDsparkWindow+1,dummy_features,nullptr,err)&&controlled_device_calls==calls,"oversize before device");
    test(!d.inject_device(0,0,1,nullptr,nullptr,err)&&controlled_device_calls==calls,"null before device");
    test(d.inject_device(0,100,128,dummy_features,nullptr,err)&&d.p_->windows[0].ctx_start==100&&d.p_->windows[0].ctx_end==228,"initial gap");
    test(d.inject_device(0,228,128,dummy_features,nullptr,err)&&d.p_->windows[0].ctx_start==100&&d.p_->windows[0].ctx_end==356,"full ring");
    test(d.inject_device(0,356,4,dummy_features,nullptr,err)&&d.p_->windows[0].ctx_start==104&&d.p_->windows[0].ctx_end==360,"ring truncates exactly");
    Pack p;p.dspark.blob_bytes=256;p.dspark.tensors["a"]={1,1000};p.dspark.tensors["blk.0.ffn_gate_inp.weight"]={0,200};p.dspark.tensors["markov_w1.weight"]={1,9999};uint64_t bytes=0;
    test(d.device_weight_bytes(p,4,bytes)&&bytes==1100+3*4*256+(256ull<<20),"legal exact weight estimate");
    p.dspark.blob_bytes=UINT64_MAX/2+1;test(!d.device_weight_bytes(p,3,bytes),"weight multiply wrapping upward refused");p.dspark.blob_bytes=256;p.dspark.tensors["bad"]={1,UINT64_MAX};test(!d.device_weight_bytes(p,4,bytes),"dense sum overflow refused");
    d.p_->markov_w1.resize(10);d.p_->experts_bytes=200;d.p_->host_accounted=220;test(d.host_bytes()==220,"actual checked host accounting");
    ErnieSession s;s.drafter_=&d;test(s.max_window()==4,"legal spec");s.m_.flag.spec=-1;test(s.max_window()==1,"signed spec stock fallback");s.m_.flag.spec=4;s.ratio=0;test(s.window_limit(1)==0,"zero ratio no modulo");s.ratio=4;test(s.window_limit(-1)==5,"signed position stock fallback");test(s.window_limit(1)==3,"legal window limit");
    test(s.ensure_hist(0,err)&&alloc_calls==0,"history no allocation");test(s.ensure_hist(100,err)&&alloc_calls==1&&allocated_bytes==400&&s.d_hist_cap_==100,"history allocate exact");test(s.ensure_hist(90,err)&&alloc_calls==1,"history retained");
    allocation_fail=true;test(!s.ensure_hist(150,err)&&alloc_calls==2&&s.d_hist_cap_==100&&free_calls==0,"allocation failure retains prior history");allocation_fail=false;test(s.ensure_hist(150,err)&&alloc_calls==3&&allocated_bytes==800&&s.d_hist_cap_==200&&free_calls==1,"history grow/replace once");
    test(!s.ensure_hist(UINT64_MAX,err)&&alloc_calls==3,"UINT64_MAX before allocation");s.d_hist_cap_=SIZE_MAX/sizeof(int32_t);test(!s.ensure_hist(s.d_hist_cap_+1,err)&&alloc_calls==3,"huge history cap before multiply");
    test(s.hand_off(10,err)&&handoff_observed==40960,"handoff legal exact bytes");auto handoff=handoff_observed;test(!s.hand_off(-1,err)&&handoff_observed==handoff,"negative handoff before copy");
    d.p_->windows[0]={0,0};s.feat_pos0_=0;s.feat_n_=3;calls=controlled_device_calls;test(s.flush_features(2,err)&&s.feat_n_==0&&controlled_device_calls==calls+1&&d.p_->windows[0].ctx_end==2,"feature flush actual q/ownership");s.feat_n_=kDsparkWindow+1;test(!s.flush_features(100,err)&&s.feat_n_==kDsparkWindow+1&&controlled_device_calls==calls+1,"malformed flush before state/dispatch");s.feat_n_=3;test(s.flush_features(-1,err)&&s.feat_n_==0&&controlled_device_calls==calls+1,"negative upto no flush");
    test(core::mf6061::flush_count(INT64_MAX,INT64_MIN,8)==8,"signed full-distance clamp");
    if(real){test(core::mf60::call_count()>c60,"MF60 actual dispatch");test(core::mf61::call_count()>c61,"MF61 actual dispatch");}
    else {test(core::mf60::call_count()==0&&core::mf61::call_count()==0,"no accepted foreign calls in fallback");}
    if(mode=="wrongversion"){
       test(core::mf61::blood_feature_slot_validate(41,{40,41,42})==-1&&core::mf61::last_status()==core::mf61::Mf61Status::AbiMismatch,"old MF61 ABI1 refused");
    }
    if(mode=="real"){
      atomic<bool> thread_ok{false};thread t([&]{thread_ok=core::mf61::blood_feature_slot_validate(42,{40,41,42})==2&&core::mf61::last_status()==core::mf61::Mf61Status::Ok;});t.join();test(thread_ok,"foreign thread registration and correct layer slot");
    }
    printf("MF60_61_ACTUAL_CONSUMER mode=%s checks=%d failures=%d calls60=%llu calls61=%llu\n",mode.c_str(),total,failures,(unsigned long long)core::mf60::call_count(),(unsigned long long)core::mf61::call_count());return failures?1:0;
}
