#include "basalt/core/mf67_69_glm_host.hpp"
#include "basalt/model/adapter.hpp"
#include <cstdlib>
#include <cstdio>
#include <map>
#include <string>
#include <vector>
#include <cstring>
#include <windows.h>
namespace basalt::core { struct ConversationKv{}; struct ExpertTier{void forget_use(){}}; }
namespace basalt::log { template<class... Ts> void info(Ts...){} }
namespace basalt::kernels {
void sample_tokens(const float*,int,int,const void*,int,const SamplerParams&,int32_t* pick,int){*pick=7;}
}
namespace basalt::models::glm5next {
namespace gh=basalt::core::mf67_69;
constexpr const char* kArch="glm5next",*kGgufArch="glm5-next";
enum class MetaType{ARRAY,NUM};
struct MetaValue{MetaType type=MetaType::NUM;uint64_t u=0;std::string s;std::vector<MetaValue> items;};
struct GgufFile{std::map<std::string,MetaValue> m;const MetaValue* get(std::string n)const{auto i=m.find(n);return i==m.end()?nullptr:&i->second;}};
struct DevTensor{std::vector<uint64_t> shape;const void* ptr{};std::string name;};
struct Geo{int idx_dim=8,kpool=4,idx_top_k=16;};
struct PromptMoe{bool ring_on(){return false;}};
struct GlmForward{
    Geo geo_;int dispatched=0;std::vector<int> pieces;PromptMoe pm;
    bool proj(const DevTensor*,const float*,float*,int,int,int,std::string&,bool);
    bool proj_at(const DevTensor*,const float*,float*,int,int,int,std::string&,bool){++dispatched;return true;}
    bool dsa_cells(int,int,int,int64_t,int&,std::string&);
    bool run(int,const int32_t*,int n,int64_t,std::string&){pieces.push_back(n);return true;}
    PromptMoe* prompt_moe(){return &pm;}
    int logit_rows(){return 1;} const float* row_logits(){return nullptr;}
};
struct CacheDims{int n_mla=2,n_mla_draft=1;};
struct Caches{CacheDims d;const CacheDims& dims(){return d;}void reset(int,int){}};
struct Model{core::ExpertTier t;core::ExpertTier* tier(){return &t;}};
static int allocs=0,copies=0;static float buf[128];constexpr int cudaSuccess=0,cudaMemcpyHostToDevice=1,cudaMemcpyDeviceToHost=2;
int cudaMalloc(void** p,size_t n){if(n>sizeof(buf))return 1;*p=buf;++allocs;return 0;}
int cudaMemcpyAsync(void*,const void*,size_t,int,int){++copies;return 0;}
int cudaGetLastError(){return 0;}int cudaStreamSynchronize(int){return 0;}
int cudaMemcpy(void* a,const void* b,size_t n,int){std::memcpy(a,b,n);return 0;}
struct GlmSession{
    bool bias_on_=false; int n_vocab_=8,stream_=0,cap=3,cache_ops=0,ring_ops=0;float* d_bias_=nullptr;
    int64_t cells_valid_=5;uint64_t context_=16;
    std::vector<float> host_bias_;GlmForward f;Caches caches_;Model model_;
    GlmForward* forward_=&f;float* logits_=buf;uint32_t* d_mask_=nullptr;float* d_resample_bias_=nullptr;
    kernels::SamplerParams sampling_;uint64_t draws_=0;int32_t picked=0,*pick_=&picked;
    model::Result set_logit_bias(const float*);
    model::Result resample_row(int,const uint32_t*,const float*,int32_t&);
    model::Result prefill_chunk(const model::PrefillRequest&);
    model::Result save_cells(std::vector<core::ConversationKv>&,int64_t);
    model::Result restore_cells(const std::vector<core::ConversationKv>&,int64_t);
    GlmForward* forward(std::string&){return &f;}
    int window_cap(){return cap;}
    void open_ring(GlmForward*,int){++ring_ops;}
};
#include "mf67_69_actual.inc"
}
using namespace basalt::models::glm5next;
namespace gh=basalt::core::mf67_69;
static int checks=0;
void ck(bool b){++checks;if(!b){printf("FAIL %d calls=%llu\n",checks,(unsigned long long)gh::calls());std::abort();}}
void gate(bool b){_putenv_s("BLOOD_MF67_69_GLM_HOST",b?"1":"0");}
void fixture(){
    GgufFile g;
    g.m["general.architecture"].s=kArch;
    for(auto k:{"block_count","embedding_length","expert_count","expert_used_count","expert_feed_forward_length","kda.head_dim","ssm.conv_kernel","attention.indexer.kpool","hyper_connection.count","nextn_predict_layers"})
        g.m[std::string(kGgufArch)+"."+k].u=1;
    auto& kinds=g.m["glm5-next.attention.head_count_kv"];kinds.type=MetaType::ARRAY;kinds.items.resize(1);
    ck(validate_meta(g).empty());kinds.items[0].u=2;ck(validate_meta(g).find("holds 2")!=std::string::npos);
    kinds.items[0].u=0;kinds.items.push_back({});ck(validate_meta(g).find("lists 2")!=std::string::npos);
    kinds.items.pop_back();g.m["glm5-next.leading_dense_block_count"].u=1;ck(validate_meta(g).find("leading_dense")!=std::string::npos);
    g.m["glm5-next.leading_dense_block_count"].u=0;g.m["glm5-next.expert_used_count"].u=2;ck(validate_meta(g).find("router keeps")!=std::string::npos);
    g.m["glm5-next.block_count"].u=INT32_MAX;g.m["glm5-next.nextn_predict_layers"].u=INT32_MAX;
    ck(drafter_layers(g).empty());
    g.m["glm5-next.block_count"].u=2;g.m["glm5-next.nextn_predict_layers"].u=2;
    g.m["glm5-next.expert_used_count"].u=1;kinds.items.resize(2);
    ck(validate_meta(g).find("drafter is block 0")!=std::string::npos);

    GlmForward f;int dummy=0;std::string err;
    DevTensor w{{4,3,2,5},&dummy,"test"};
    ck(f.proj(&w,nullptr,nullptr,1,30,4,err,false)&&f.dispatched==1);
    ck(!f.proj(&w,nullptr,nullptr,1,6,4,err,false)&&f.dispatched==1);
    w.shape={4,2,UINT64_MAX};ck(!f.proj(&w,nullptr,nullptr,1,1,4,err,false)&&f.dispatched==1);
    w.shape.clear();ck(!f.proj(&w,nullptr,nullptr,1,1,4,err,false)&&f.dispatched==1);
    int sel=0;ck(f.dsa_cells(0,0,3,6,sel,err)&&sel==5&&f.dispatched==2); // n_new=1,n_pool=2,n_top=2
    ck(!f.dsa_cells(0,0,3,-1,sel,err)&&f.dispatched==2);
    f.geo_.kpool=0;ck(!f.dsa_cells(0,0,3,6,sel,err)&&f.dispatched==2);
    GlmSession s;float bias[8]{};allocs=copies=0;
    ck(s.set_logit_bias(bias).ok()&&allocs==1&&copies==1&&s.bias_on_);
    ck(s.set_logit_bias(bias).ok()&&allocs==1&&copies==2);
    ck(s.set_logit_bias(nullptr).ok()&&!s.bias_on_);
    uint32_t mask[1]{UINT32_MAX};int32_t token=-1;
    ck(s.resample_row(0,mask,bias,token).ok()&&token==7&&allocs==3&&copies==4&&s.draws_==1);
    ck(s.resample_row(0,mask,bias,token).ok()&&allocs==3&&copies==6&&s.draws_==2);
    ck(!s.resample_row(-1,mask,bias,token).ok()&&copies==6);
    s.n_vocab_=-1;ck(!s.set_logit_bias(bias).ok()&&!s.bias_on_&&copies==6);
    ck(!s.resample_row(0,mask,bias,token).ok()&&copies==6&&s.draws_==2);
    basalt::model::PrefillRequest r;int32_t tok[8]{};r.tokens=tok;
    r.n_tokens=-1;ck(!s.prefill_chunk(r).ok()&&s.ring_ops==0);
    r.n_tokens=8;s.cap=0;ck(!s.prefill_chunk(r).ok()&&s.f.pieces.empty());
    s.cap=3;ck(s.prefill_chunk(r).ok()&&s.f.pieces==std::vector<int>({3,3,2})&&s.cells_valid_==8);
    std::vector<basalt::core::ConversationKv> kv(3);
    ck(!s.save_cells(kv,-1).ok()&&s.cache_ops==0);
    ck(!s.save_cells(kv,9).ok()&&s.cache_ops==0);
    ck(s.save_cells(kv,8).ok()&&s.cache_ops==1);
    ck(!s.restore_cells(kv,-1).ok()&&s.cache_ops==1);
    ck(s.restore_cells(kv,8).ok()&&s.cache_ops==2);
    kv.pop_back();ck(!s.restore_cells(kv,8).ok()&&s.cache_ops==2);
    s.caches_.d.n_mla=-1;ck(!s.restore_cells(kv,8).ok()&&s.cache_ops==2);
}
int main(int argc,char** argv){
    gate(false);fixture();ck(gh::calls()==0);gate(true);fixture();
    const bool real=argc>1&&std::string(argv[1])=="real";
    if(real)ck(gh::calls()>0);else ck(gh::calls()==0);
    gh::Output x{};ck(!gh::plan(gh::Op::Product,x,UINT64_MAX/2+2,3));
    ck(!gh::plan(gh::Op::SharedWidth,x,INT32_MAX,2));
    ck(gh::plan(gh::Op::MaskBytes,x,33)&&x[2]==8);
    ck(gh::plan(gh::Op::Dispatch,x,45,3,45)&&x[2]==0&&x[3]==0);
    ck(gh::plan(gh::Op::HeadBytes,x,128,4)&&x[2]==32);
    ck(gh::plan(gh::Op::Q8Row,x,4096)&&x[2]==4352);
    if(real){
      HMODULE h=GetModuleHandleW(L"blood_m193.dll");ck(h!=nullptr);
      using Fn=uint64_t(*)(const uint8_t*,size_t,uint8_t*,size_t,uint8_t*,size_t);
      auto f=reinterpret_cast<Fn>(GetProcAddress(h,"mf67_69_glm_host_v2"));
      auto enter=reinterpret_cast<int32_t(*)()>(GetProcAddress(h,"blood_thread_enter"));
      auto leave=reinterpret_cast<void(*)()>(GetProcAddress(h,"blood_thread_leave"));
      ck(f&&enter&&leave&&enter()==0);
      gh::Input in{2,uint64_t(gh::Op::Product),4,8,0,0};uint8_t err[64]{};
      auto call=[&](size_t ni,size_t no){return f(reinterpret_cast<const uint8_t*>(in.data()),ni,reinterpret_cast<uint8_t*>(x.data()),no,err,sizeof(err));};
      ck(call(sizeof(in),sizeof(x))==0&&x[2]==32);ck(call(16,sizeof(x))!=0);ck(call(sizeof(in),8)!=0);
      in[2]=UINT64_MAX/2+2;in[3]=3;ck(call(sizeof(in),sizeof(x))!=0);leave();
    }
    printf("MF67-69 actual projection, meta, prefill, bias/resample; DSA and save/restore pre-dispatch prefixes PASS %d calls=%llu\n",checks,(unsigned long long)gh::calls());
}
