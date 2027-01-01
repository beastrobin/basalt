#include "models/glm5next/host_bounds.hpp"
#include "basalt/core/mf25_glm5next_forward_host.hpp"
#include <cstdlib>
#include <cstdio>
#include <limits>
#include <string>
namespace basalt::models::glm5next {
constexpr float kGateLowerBound=-5.f;
struct GlmForward{
    Geometry geo_;std::string err;
    struct Session{uint64_t ctx=1048576;uint64_t context()const{return ctx;}const Session& caches()const{return *this;}} session_;
    int owner_allocs=0,owner_frees=0,observed_D=0,observed_sh=0,observed_wider=0,observed_top=0,observed_sel=0;
    uint64_t observed_pools=0;
    void ctor_preflight(std::string&);
    void free_scratch(){++owner_frees;}
    bool grow(int,std::string&);
    static size_t checkpoint_bytes(const Geometry&,uint64_t);
};
}
#include "glm_bounds_actual.inc"
using namespace basalt::models::glm5next;
using basalt::core::Json;
namespace gh=basalt::core::mf67_69;
struct Fixture{
    Json meta;
    Fixture(){
        meta.type=Json::Type::Object;auto& g=meta.members["geometry"];g.type=Json::Type::Object;
        auto set=[&](const char* k,uint64_t n){auto& v=g.members[k];v.type=Json::Type::Int;v.u=n;};
        for(auto [k,v]:std::initializer_list<std::pair<const char*,uint64_t>>{
            {"block_count",46},{"nextn_predict_layers",1},{"leading_dense_block_count",3},{"embedding_length",4096},
            {"vocab_size",154880},{"attention.head_count",32},{"attention.key_length",256},{"attention.value_length",256},
            {"attention.q_lora_rank",1024},{"attention.kv_lora_rank",512},{"kda.head_dim",128},{"ssm.conv_kernel",4},
            {"attention.indexer.head_count",16},{"attention.indexer.key_length",128},{"attention.indexer.top_k",2048},
            {"attention.indexer.kpool",4},{"expert_count",288},{"expert_used_count",8},{"expert_shared_count",1},
            {"expert_feed_forward_length",2048},{"feed_forward_length",12288},{"hyper_connection.count",4},
            {"hyper_connection.sinkhorn_iterations",20},{"context_length",1048576},{"expert_shared_feed_forward_length",4096}})
            set(k,v);
        for(auto [k,v]:std::initializer_list<std::pair<const char*,double>>{{"kda.gate_lower_bound",-5.0},{"expert_weights_scale",2.5},
             {"hyper_connection.epsilon",1e-6},{"attention.layer_norm_rms_epsilon",1e-5}}){
            g.members[k].type=Json::Type::Float;g.members[k].f=v;
        }
        auto& kinds=g.members["attention.head_count_kv"];kinds.type=Json::Type::Array;kinds.count=46;
        for(int i=0;i<46;++i){Json x;x.type=Json::Type::Int;x.u=i%2;kinds.items.push_back(x);}
    }
    Json& at(const char* name){return meta.members["geometry"].members[name];}
    bool read(Geometry& out,std::string& err){return read_geometry(meta,meta.get("geometry"),"fixture",out,err);}
};
int checks=0;
void ck(bool b){++checks;if(!b){std::printf("FAIL %d calls=%llu\n",checks,(unsigned long long)gh::calls());std::abort();}}
void gate(bool x){_putenv_s("BLOOD_MF67_69_GLM_HOST",x?"1":"0");}
void run(){
    Fixture f;Geometry good;std::string err;
    ck(f.read(good,err)&&good.n_head==32&&good.shared_ffn()==4096&&good.kinds.size()==46);
    GlmForward fw;fw.geo_=good;fw.ctor_preflight(err);ck(fw.owner_allocs==1&&fw.observed_D==4096);
    ck(fw.grow(8192,err)&&fw.owner_frees==1&&fw.observed_D==4096&&fw.observed_sh==4096&&fw.observed_wider==8192&&
       fw.observed_pools==1048576/4&&fw.observed_top==512&&fw.observed_sel==2051);
    // Every invalid actual grow prefix leaves existing scratch untouched.
    for(int i=0;i<7;++i){
        fw.geo_=good;fw.session_.ctx=1048576;
        if(i==0)fw.geo_.n_head=INT32_MAX;
        if(i==1)fw.geo_.n_shared=INT32_MAX;
        if(i==2)fw.geo_.kpool=0;
        if(i==3)fw.session_.ctx=UINT64_MAX;
        if(i==4){fw.geo_.v_dim=INT32_MAX;}
        if(i==5){fw.geo_.idx_heads=INT32_MAX;}
        if(i==6){fw.geo_.gate_lower_bound=1e30f;}
        int prev_allocs=fw.owner_allocs,prev_frees=fw.owner_frees;
        fw.ctor_preflight(err);ck(fw.owner_allocs==prev_allocs);
        if(i!=6)ck(!fw.grow(8192,err)&&fw.owner_frees==prev_frees);
    }
    fw.geo_=good;fw.session_.ctx=1048576;
    ck(!fw.grow(-1,err)&&fw.owner_frees==1);
    fw.geo_.kpool=1;fw.session_.ctx=INT32_MAX;
    ck(!fw.grow(INT32_MAX,err)&&fw.owner_frees==1);
    for(int i=0;i<11;++i){
        Fixture bad;Geometry out=good;
        if(i==0)bad.at("attention.head_count").u=UINT64_MAX;
        if(i==1)bad.at("attention.indexer.kpool").u=0;
        if(i==2){auto& v=bad.at("attention.head_count");v.type=Json::Type::Float;v.f=1.5;}
        if(i==3){auto& v=bad.at("attention.head_count");v.type=Json::Type::Float;v.f=std::numeric_limits<double>::infinity();}
        if(i==4){auto& v=bad.at("attention.head_count");v.type=Json::Type::Float;v.f=std::numeric_limits<double>::quiet_NaN();}
        if(i==5)bad.at("attention.head_count_kv").count=UINT64_MAX;
        if(i==6)bad.at("nextn_predict_layers").u=INT32_MAX;
        if(i==7)bad.at("expert_shared_feed_forward_length").u=UINT64_MAX;
        if(i==8)bad.at("context_length").u=UINT64_MAX;
        if(i==9)bad.at("attention.head_count").neg=true;
        if(i==10){auto& v=bad.at("swiglu_clamp_exp");v.type=Json::Type::Array;v.count=46;v.items.resize(46);v.items[0].type=Json::Type::String;}
        ck(!bad.read(out,err)&&out.n_head==good.n_head&&out.kinds==good.kinds&&out.context_length==good.context_length);
    }
    // Exact stock selection: cold contexts still reserve one full pool plus tail.
    int top=0,stride=0;ck(host_bounds::selection(good,1,top,stride)&&top==1&&stride==7);
    ck(draft_selection_stride(good,1048576)==2051);
    ck(kda_first_floats(good)==uint64_t(4096)*(128+9));
    ck(GlmForward::checkpoint_bytes(good,1048576)==8+uint64_t(4096+2051)*4);

}
int main(int argc,char**argv){
    gate(false);run();ck(gh::calls()==0);gate(true);run();
    bool real=argc>1&&(std::string(argv[1])=="real"||std::string(argv[1])=="mf25");ck(real?gh::calls()>0:gh::calls()==0);
#ifdef BLOOD_MF25_GLM5NEXT_FORWARD_HOST
    if(argc>1&&std::string(argv[1])=="mf25"){
        _putenv_s("BLOOD_MF25_GLM5NEXT_FORWARD_HOST","1");
        Fixture f;Geometry g;std::string err;ck(f.read(g,err));
        const auto before=basalt::core::mf25::call_count();
        ck(draft_selection_stride(g,1048576)==2051);
        ck(kda_first_floats(g)==uint64_t(4096)*(128+9));
        ck(GlmForward::checkpoint_bytes(g,1048576)==8+uint64_t(4096+2051)*4);
        ck(basalt::core::mf25::call_count()>before);
        _putenv_s("BLOOD_MF25_GLM5NEXT_FORWARD_HOST","0");
    }
#endif

    printf("GLM actual pack geometry owner + ctor/grow preallocation prefixes PASS %d calls=%llu\n",checks,(unsigned long long)gh::calls());
}
