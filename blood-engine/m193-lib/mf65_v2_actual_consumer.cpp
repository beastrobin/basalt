// CPU-only actual source slices; no GPU, model, or device allocation.
#include "basalt/core/mf65_ernie55_session_init_card_host.hpp"
#include "basalt/core/mf66_ernie55_adapter_checks.hpp"
#include <windows.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>
#include <array>
#include <thread>
#include <atomic>
namespace core=basalt::core;
namespace m=core::mf65;
namespace basalt::core {struct OnDevice{explicit OnDevice(int){}};namespace window_sync{inline int host_sync(int){return 0;}}}
struct Copy{void* dst;const void* src;size_t n;int dir;};
static std::vector<Copy> copies;
static std::vector<size_t> allocs;
static int fail_copy=0;
constexpr int cudaMemcpyDeviceToHost=1,cudaMemcpyHostToDevice=2;
int cudaMemcpyAsync(void* d,const void* s,size_t n,int dir,int){copies.push_back({d,s,n,dir});return fail_copy&&int(copies.size())==fail_copy?1:0;}
template<class T>int cudaMalloc(T** p,size_t n){allocs.push_back(n);static T fake{};*p=&fake;return 0;}
bool ck(int code,const char* what,std::string& err){if(code){err=what;return false;}return true;}
struct ErnieSession{
    struct Geo{int n_layers=4,hca_head_dim=512,mla_kv_lora=512,mla_qk_rope=64,idx_dim=128,n_used=8,n_vocab=100003,n_embd=4096,window=128;
        std::vector<int> compress_ratios{4,1,128,1};bool is_dsa(int l)const{return l%2!=0;}
    }g_;
    struct MockModel{int64_t ctx=65536;int64_t context()const{return ctx;}
        int card_of(int l)const{return l/2;}int head_card()const{return 1;}
    }m_;
    struct H{size_t win_bytes=0,comp_bytes=0,state_bytes=0;};
    struct D{size_t kv_bytes=0,idx_bytes=0;};
    std::vector<H> hca_=std::vector<H>(4);std::vector<D> dsa_=std::vector<D>(4);
    int nc_=2,win_cap_=128,actual_decode=0;size_t actual_logits=0,cut_slice_bytes_=128;
    size_t hrow=576,drow=640,irow=80;
    float staging[128]{};void* cut_host_=staging;
    struct Card{int dev=1,stream=2;}o;int stream_=1;
    int after=0;void after_join(){++after;}
    size_t hca_row_bytes()const{return hrow;}size_t dsa_row_bytes()const{return drow;}size_t idx_row_bytes()const{return irow;}
    bool init(std::string&);bool init_card(int,std::string&);bool bounce(size_t,const float*,float*,std::string&);
    bool device_bias(float*&,const float*,std::string&);bool device_mask(uint32_t*&,const uint32_t*,std::string&);
    static constexpr int kMaxDecodeWindow=8,kHcaWinCap=128;
};
#include "mf65_actual.inc"
static int checks=0;
void check(bool b){++checks;if(!b){printf("FAIL %d status=%d calls=%llu\n",checks,int(m::last_status()),(unsigned long long)m::calls());fflush(stdout);std::abort();}}
void gate(bool v){_putenv_s("BLOOD_MF65_ERNIE55_SESSION_INIT_CARD_HOST",v?"1":"0");}
void owner(){
    ErnieSession s;std::string err;const auto before_init=m::calls();
    check(s.init(err)&&m::calls()==before_init);
    check(s.init_card(0,err)&&s.actual_decode==64&&s.actual_logits==0);
    check(s.hca_[0].win_bytes==128*576&&s.hca_[0].comp_bytes==(65536/4+2)*576&&s.hca_[0].state_bytes==4*512*4&&s.hca_[2].win_bytes==0);
    check(s.dsa_[1].kv_bytes==65536*640&&s.dsa_[1].idx_bytes==65536*80&&s.dsa_[3].kv_bytes==0);
    check(s.init_card(1,err)&&s.actual_logits==8*100003&&s.hca_[2].comp_bytes==(65536/128+2)*576);
    check(s.dsa_[3].kv_bytes==65536*640);
    const auto before_bad=m::calls();
    ErnieSession bad;bad.m_.ctx=INT64_MAX;check(!bad.init(err));check(!bad.init_card(0,err)&&bad.hca_[0].win_bytes==0&&bad.dsa_[1].kv_bytes==0);
    bad=ErnieSession{};bad.g_.n_used=-1;check(!bad.init_card(0,err)&&bad.actual_decode==0);
    bad=ErnieSession{};bad.g_.n_vocab=INT32_MAX;check(!bad.init(err));check(!bad.init_card(1,err)&&bad.actual_logits==0&&bad.hca_[2].win_bytes==0);
    bad=ErnieSession{};bad.drow=SIZE_MAX;check(!bad.init(err));check(!bad.init_card(0,err)&&bad.hca_[0].win_bytes==0&&bad.dsa_[1].kv_bytes==0);
    check(m::calls()==before_bad);
    std::array<float,256> from{},to{};copies.clear();s.after=0;
    check(s.bounce(324,from.data(),to.data(),err)&&copies.size()==6&&s.after==1);
    for(size_t i=0;i<3;++i){size_t off=i*128,n=std::min<size_t>(128,324-off);
        check(copies[2*i].dir==1&&copies[2*i].src==reinterpret_cast<const uint8_t*>(from.data())+off&&copies[2*i].n==n);
        check(copies[2*i+1].dir==2&&copies[2*i+1].dst==reinterpret_cast<uint8_t*>(to.data())+off&&copies[2*i+1].n==n);}
    copies.clear();fail_copy=3;check(!s.bounce(324,from.data(),to.data(),err)&&copies.size()==3&&s.after==1);fail_copy=0;
    copies.clear();s.cut_slice_bytes_=0;check(!s.bounce(324,from.data(),to.data(),err)&&copies.empty());s.cut_slice_bytes_=128;
    copies.clear();check(s.bounce(0,from.data(),to.data(),err)&&copies.empty());
    float* bias=nullptr;uint32_t* mask=nullptr;uint32_t host=0;allocs.clear();copies.clear();
    check(s.device_bias(bias,from.data(),err)&&allocs.back()==400012&&copies.back().n==400012);
    check(s.device_mask(mask,&host,err)&&allocs.back()==((100003+31)/32)*4&&copies.back().n==allocs.back());
    check(s.device_bias(bias,from.data(),err)&&allocs.size()==2);
    copies.clear();s.g_.n_vocab=-1;check(!s.device_bias(bias,from.data(),err)&&!s.device_mask(mask,&host,err)&&copies.empty()&&allocs.size()==2);
}
void metadata(){
    core::Json j;int out=-1;check(core::mf66::route_top_k(nullptr,out)&&out==0);
    j.type=core::Json::Type::Int;for(uint64_t v:{1ull,8ull,32ull}){j.u=v;check(core::mf66::route_top_k(&j,out)&&out==int(v));}
    for(uint64_t v:{0ull,33ull,UINT64_MAX}){j.u=v;check(!core::mf66::route_top_k(&j,out)&&out==0);}
    j.u=8;j.neg=true;check(!core::mf66::route_top_k(&j,out));j.neg=false;j.type=core::Json::Type::Float;
    for(double v:{1.,4.,32.}){j.f=v;check(core::mf66::route_top_k(&j,out)&&out==int(v));}
    for(double v:{-1.,0.,1.5,33.,std::numeric_limits<double>::infinity(),std::numeric_limits<double>::quiet_NaN()}){
        j.f=v;check(!core::mf66::route_top_k(&j,out));}
    j.type=core::Json::Type::String;check(!core::mf66::route_top_k(&j,out));
}
void boundary(){
    m::Plan p;check(m::slices(SIZE_MAX,2,p)&&p.first==SIZE_MAX/2+1);
    check(m::slices(SIZE_MAX,SIZE_MAX,p)&&p.first==1);
    check(m::slices(0,1,p)&&p.first==0);check(!m::slices(1,0,p));
    check(m::dsa(INT64_MAX,2,1,p)&&p.first==UINT64_MAX-1&&p.second==INT64_MAX);
    check(!m::dsa(INT64_MAX,3,1,p));check(!m::hca(INT64_MAX,1,1,1,1,p));
    check(!m::decode(INT_MAX,32,p));check(!m::decode(8,-1,p));check(!m::bias(-1,p));check(!m::mask(0,p));
    check(m::mask(32,p)&&p.first==4);check(m::mask(33,p)&&p.first==8);
}
void raw(){
    auto h=GetModuleHandleW(L"blood_m193.dll");check(h!=nullptr);
    using Fn=uint64_t(*)(uint8_t*,size_t,uint8_t*,size_t,uint8_t*,size_t);
    auto f=reinterpret_cast<Fn>(GetProcAddress(h,"mf65_ernie55_session_init_card_host_v2"));
    auto abi=reinterpret_cast<uint32_t(*)()>(GetProcAddress(h,"mf65_ernie55_session_init_card_host_v2_abi"));
    auto enter=reinterpret_cast<int32_t(*)()>(GetProcAddress(h,"blood_thread_enter"));
    auto leave=reinterpret_cast<void(*)()>(GetProcAddress(h,"blood_thread_leave"));
    check(f&&abi&&enter&&leave&&enter()==0&&abi()==2);
    const std::array<m::Input,9> cases={m::request(m::Mode::Hca,{65536,128,4,576,512}),m::request(m::Mode::Dsa,{65536,640,80}),
        m::request(m::Mode::Decode,{8,8}),m::request(m::Mode::Logits,{8,100003}),m::request(m::Mode::Bias,{100003}),
        m::request(m::Mode::Mask,{33}),m::request(m::Mode::Slice,{SIZE_MAX,2}),m::request(m::Mode::Dsa,{INT64_MAX,2,1}),m::request(m::Mode::Slice,{SIZE_MAX,SIZE_MAX})};
    for(auto in:cases){
        m::Output out{},expect{};std::array<uint8_t,64> err{};
        auto call=[&](size_t ni,size_t no){return f(reinterpret_cast<uint8_t*>(in.data()),ni,reinterpret_cast<uint8_t*>(out.data()),no,err.data(),err.size());};
        check(m::stock(in,expect)&&call(sizeof(in),sizeof(out))==0&&out==expect);
        for(size_t n:{0,8,16,24,55})check(call(n,sizeof(out))!=0);
        check(call(sizeof(in),16)!=0);check(call(sizeof(in),sizeof(out)-1)!=0);
        auto x=in;in[0]=1;check(call(sizeof(in),sizeof(out))!=0);in=x;in[1]=77;check(call(sizeof(in),sizeof(out))!=0);
    }
    leave();
}
int main(int argc,char**argv){
    std::string mode=argc>1?argv[1]:"real";
    gate(false);owner();metadata();boundary();check(m::calls()==0);
    gate(true);owner();metadata();boundary();auto n=m::calls();
    if(mode=="real"){check(n==13);raw();std::atomic<int> bad{0};std::array<std::thread,8> ts;
        for(auto& t:ts)t=std::thread([&]{for(int i=0;i<50;++i){m::Plan p;if(!m::mask(33,p)||p.first!=8)++bad;}});
        for(auto& t:ts)t.join();check(bad==0&&m::calls()==n);  // pure plan probes are not consumption
    }else check(n==0);
    printf("MF65 v2 actual CPU preflight/owner/transfer + MF66 metadata %s PASS %d checks calls=%llu\n",mode.c_str(),checks,(unsigned long long)m::calls());
}
