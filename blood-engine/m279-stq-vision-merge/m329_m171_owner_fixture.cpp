// M329 deterministic model/encoder substitute, linked to actual M263 owner and GENI marshaller.
// No real weights, inference or device operations.
#include "basalt/core/model_file.hpp"
#include "basalt/vision/mmproj.hpp"
#include "basalt/vision/encoder_cpu.hpp"
#include "gemm_cpu.hpp"
#include <atomic>
#include <cstdlib>
static std::atomic<int> releases{0},opens{0},encodes{0},fail_after{0};
extern "C" __declspec(dllexport) int m329_fixture_releases(){return releases.load();}
extern "C" __declspec(dllexport) int m329_fixture_opens(){return opens.load();}
extern "C" __declspec(dllexport) int m329_fixture_encodes(){return encodes.load();}
extern "C" __declspec(dllexport) int m329_fixture_fail_after(int n){fail_after.store(n);return 0;}
extern "C" __declspec(dllexport) int m328_fixture_env(const char* name,const char* value){return _putenv_s(name,value);}
namespace basalt::core {
bool ModelFile::open(const std::string&,std::string&,bool){++opens;return true;}
FileRange ModelFile::range(const std::string&) const {return FileRange("synthetic-owner-fixture",0,1);}
bool ModelFile::load_meta(std::string&){return true;}
bool FileRange::exists() const{return false;}
const Json* Json::get(const std::string& key) const {auto i=members.find(key);return i==members.end()?nullptr:&i->second;}
}
namespace basalt::platform { void MappedFile::reset(){} }
namespace basalt::vision {
bool Mmproj::open(const core::FileRange&,std::string&,const char*) {hp_.proj=4;map_=this;return true;}
void Mmproj::release(){if(map_){++releases;map_=nullptr;}}
Mmproj::~Mmproj(){release();}
bool CpuEncoder::init(const Mmproj& mp,int,bool,bool,std::string&){mp_=&mp;return true;}
bool CpuEncoder::encode(const std::vector<float>& pixels,Size canvas,std::vector<float>& emb,const TapFn&){
    const int n=++encodes;
    if(n==fail_after.load())return false;
    if(canvas.w<=0||canvas.h<=0||pixels.size()!=size_t(canvas.w)*size_t(canvas.h)*3)return false;
    const size_t count=size_t(canvas.w/32)*size_t(canvas.h/32)*4;
    emb.resize(int64_t(n)==-int64_t(fail_after.load())?count-1:count);
    for(size_t i=0;i<emb.size();++i)emb[i]=float(i%17)*0.0625f;
    return true;
}
void gemm_bf16w(const float*,const uint16_t*,float*,int,int,int,int,bool){}
void gemm_f32w(const float*,const float*,float*,int,int,int,int){}
int (*g_m202_ln)(const float*,const float*,const float*,float*,int,int,float)=nullptr;
int g_m202_ln_calls=0;
int (*g_m202_gelu)(const float*,const float*,float*,int,int)=nullptr;
int g_m202_gelu_calls=0;
int (*g_m217_softmax)(float*,int,int,float)=nullptr;
std::atomic<int> g_m217_softmax_calls{0};
int (*g_m212_table)(int,int,float,float*,float*)=nullptr;int g_m212_table_calls=0;
int (*g_m212_rot)(const float*,const float*,const float*,float*,int,int,int,int)=nullptr;int g_m212_rot_calls=0;
int (*g_m212_pos)(const float*,const float*,const float*,int,int,int,int,int)=nullptr;int g_m212_pos_calls=0;
int (*g_m223_residual)(float*,const float*,const float*,int,int)=nullptr;int g_m223_residual_calls=0;
int (*g_m223_merge)(float*,const float*,int,int)=nullptr;int g_m223_merge_calls=0;
int (*g_m227_layout)(const float*,float*,float*,int,int,int,int)=nullptr;int g_m227_layout_calls=0;
int (*g_m229_head_scatter)(const float*,float*,int,int,int,int,int)=nullptr;std::atomic<int> g_m229_head_scatter_calls{0};
int (*g_m235_q_gather)(const float*,float*,int,int,int,int,int)=nullptr;std::atomic<int> g_m235_q_gather_calls{0};
int (*g_m239_qkv_bias)(float*,const float*,int,int)=nullptr;std::atomic<int> g_m239_qkv_bias_calls{0};
int g_m212_err=0,g_m244_blood_graph=0,g_m244_graph_entry_calls=0;
}
extern "C" __declspec(dllexport) unsigned m328_fixture_hook_mask(){
    using namespace basalt::vision;
    return (g_m202_ln?1u:0u)|(g_m202_gelu?2u:0u)|(g_m217_softmax?4u:0u)|
        (g_m212_table?8u:0u)|(g_m212_rot?16u:0u)|(g_m212_pos?32u:0u)|
        (g_m223_residual?64u:0u)|(g_m223_merge?128u:0u)|(g_m227_layout?256u:0u)|
        (g_m229_head_scatter?512u:0u)|(g_m235_q_gather?1024u:0u)|(g_m239_qkv_bias?2048u:0u)|
        (g_m244_blood_graph?4096u:0u);
}
extern "C" {
void m244_set_ophooks(uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t){}
void m244_set_gemm(uint64_t,uint64_t){}
uint64_t m244_read_counts(int){return 0;}
}
