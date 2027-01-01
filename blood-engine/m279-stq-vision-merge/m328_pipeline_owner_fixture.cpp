// Controlled stubs for MODEL/MMPROJ/ENCODER only. The actual m263 pipeline
// lifecycle TU and fresh real Blood M294 routing DLL are linked unchanged.
// This deliberately does not implement or claim inference or file mapping.
#include "basalt/core/model_file.hpp"
#include "basalt/vision/mmproj.hpp"
#include "basalt/vision/encoder_cpu.hpp"
#include "gemm_cpu.hpp"
#include <atomic>
#include <cstdlib>
static int releases=0;
extern "C" __declspec(dllexport) int m328_fixture_releases(){return releases;}
extern "C" __declspec(dllexport) int m328_fixture_env(const char* name,const char* value){return _putenv_s(name,value);}
namespace basalt::core {
bool ModelFile::open(const std::string&,std::string&,bool){return true;}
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
bool CpuEncoder::encode(const std::vector<float>&,Size,std::vector<float>&,const TapFn&){return false;}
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
void m263_set_geni(uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t){}
int64_t m263_geni_marshal(){return -1;}
void m263_set_ctx(uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t){}
int64_t m263_ctx_dims(){return -1;}
}
