#include <atomic>
#include <windows.h>
#include <thread>
#include <iostream>
#include <string>
#include "mf57_pack_consumer.inc"
#include "models/glm5next/prompt_moe.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/core/mf58_glm5next_adapter_host.hpp"
#include "basalt/core/mf59_glm5next_prompt_moe_host.hpp"
#include "basalt/core/mf59_checked_math.hpp"
namespace a=basalt::core::mf57;namespace b=basalt::core::mf58;namespace c=basalt::core::mf59;
namespace g=basalt::models::glm5next;
static std::atomic<int> cases{},failures{};
static void ck(bool ok,const char* what){++cases;if(!ok){++failures;std::cerr<<what<<" FAIL\n";}}
static std::atomic<int> fits_calls{},layout_calls{};
static bool fixture_built=true;
// Isolated CPU dependencies for actual prompt_moe_usable consumer; no inference/device call.
namespace basalt::prefill::mmq {
bool built(){return fixture_built;}
bool fits(int t,int64_t){++fits_calls;return t!=3;}
size_t read_past_bytes(int,int64_t){return 0;}
}
namespace basalt::kernels {
NativeExpertLayout native_expert_layout(int gu,int,int64_t,int64_t ff,float,int){++layout_calls;NativeExpertLayout L{};L.gu_type=gu;L.up_type=gu==4?gu+1:gu;L.gu_row=8;L.up_off=(gu==5)?0:ff*8;return L;}
}
extern "C" size_t ggml_type_size(enum ggml_type){return 8;}
static bool use(const std::string& text,std::vector<g::ExpertLayer>& out){
 std::istringstream is(text);std::string err;return g::parse_expert_layout(is,"layout",3,8,out,err);
}
static bool pool(const std::string& row,std::map<std::string,g::TensorRef>& out){
 basalt::core::ModelFile::Section s;s.offset=100;s.bytes=16;
 std::istringstream is("# dense index v3\n# align 16 bytes 16 tensors 1\n"+row+"\n");
 std::string err;return g::parse_pool_index(is,&s,"index","pool",out,err);
}
int main(int argc,char**argv){
 std::string mode=argc>1?argv[1]:"real";
 bool enabled=true; /* OFF/ZERO compiled fixtures deliberately request runtime gate. */ bool real=mode=="real";bool fake=mode=="fake";
 constexpr auto ae="BLOOD_MF57_GLM5NEXT_PACK_HOST",be="BLOOD_MF58_GLM5NEXT_ADAPTER_HOST",ce="BLOOD_MF59_GLM5NEXT_PROMPT_MOE_HOST";
 _putenv_s(ae,enabled?"1":"");_putenv_s(be,enabled?"1":"");_putenv_s(ce,enabled?"1":"");
 // First-use concurrent calls, real DLL registration or typed missing/wrong version fallback.
 auto status=[&](auto s){const int st=(int)s;if(real||fake)return st==0;if(mode=="missing")return st==1;if(mode=="noversion"||mode=="wrongversion"||mode=="zeroversion")return st==10;return st==6;};
 std::thread th[8];for(auto& t:th)t=std::thread([&]{for(int i=0;i<32;i++){
  a::blood_geometry_validate(3,8,3);ck(status(a::last_status()),"MF57 first-use status");
  b::blood_max_slots_validate(0);ck(status(b::last_status()),"MF58 first-use status");
  c::blood_ring_slot_validate(5);ck(status(c::last_status()),"MF59 first-use status");
 }});for(auto&t:th)t.join();
 auto call0=a::call_count();
 for(auto row:{"# experts v7\n0 2 2 0\n","# experts v7\n0 2 2 0 16\n","# experts v7\n0 2 2 0 no 2\n","# experts v7\na 2 2 0 16 2\n","# experts v7\n4 2 2 0 16 2\n","# experts v7\n0 4294967298 2 0 16 4294967298\n"}){
  std::vector<g::ExpertLayer> e; ck(!use(row,e)&&e.empty(),"malformed parser refuses without write");
 }
 ck(a::call_count()==call0,"malformed parse does not dispatch");
 {std::vector<g::ExpertLayer> e;ck(use("# experts v7\n0 2 2 0 16 2\n",e)&&e.size()==1&&e[0].blob_bytes==16,"valid layout");}
 {std::vector<g::ExpertLayer> e;ck(!use("# experts v7\n0 2 2 0 16 2\n1 2 2 16 16 3\n",e)&&e.size()==1&&e[0].blob_bytes==16,"layout early success later stock failure");}
 {basalt::core::Json geo,j;j.type=basalt::core::Json::Type::Array;j.count=65;j.items.resize(64);geo.members.emplace("key",j);std::string err;std::vector<float> v;auto n=a::call_count();ck(!g::clamp_array(geo,"key",65,v,err)&&v.empty()&&a::call_count()==n,"truncated array refusal");
  j.count=64;geo.members["key"]=j;ck(g::clamp_array(geo,"key",64,v,err)&&v.size()==64,"valid clamp array");}
 {std::map<std::string,g::TensorRef> o;ck(pool("x 0 2 4 12 4 12 3 0 0 0 0",o)&&o.at("x").offset==104&&o.at("x").bytes==12,"pool valid boundary");
  o.clear();ck(!pool("x 0 2 18446744073709551615 2 0 2 1 0 0 0 0",o)&&o.empty(),"pool wrap rejected");
  o.clear();ck(!pool("x 0 2 12 8 12 8 2 0 0 0 0",o)&&o.empty(),"pool overrun");
  o.clear();ck(pool("x 0 0 18446744073709551615 2 0 2 1 0 0 0 0",o)&&o.empty(),"stock quantized skip");}
 {g::Pack p;p.geo.n_embd=64;p.geo.n_ff_exp=8;p.geo.n_used=4;
  p.experts={{2,2,0,64},{3,2,64,64},{2,2,128,64}};fits_calls=layout_calls=0;
  ck(!g::prompt_moe_usable(p)&&fits_calls==3&&layout_calls==1,"eligible first then unsupported later; no later reads");
  p.experts[1].gu_type=4;fits_calls=layout_calls=0;ck(!g::prompt_moe_usable(p)&&fits_calls==4&&layout_calls==2,"later layout mismatch");
  p.experts[1].gu_type=5;fits_calls=layout_calls=0;ck(!g::prompt_moe_usable(p)&&fits_calls==4&&layout_calls==2,"later offset mismatch");
  p.experts[1].gu_type=2;ck(g::prompt_moe_usable(p)&&g::prompt_stage_stride(p)==64&&g::prompt_moe_fixed_bytes(p)>0,"eligible fixture exact stride and nonzero fixed");
  p.experts[1].blob_bytes=UINT64_MAX;ck(!g::prompt_moe_usable(p)&&g::prompt_stage_stride(p)==0,"stride overflow refuses before allocation");
  fixture_built=false;fits_calls=layout_calls=0;ck(!g::prompt_moe_usable(p)&&fits_calls==0&&layout_calls==0,"not built short circuits");}
 if(real||fake){auto n=c::call_count();
  ck(c::blood_prompt_stage_stride_validate(0,5)==0&&c::last_status()==c::Mf59Status::InvalidOutput,"zero unit refuses");
  ck(c::blood_prompt_stage_stride_validate(16,UINT64_MAX)==0&&c::last_status()==c::Mf59Status::InvalidOutput,"stride overflow rejects");
  ck(c::blood_prompt_moe_rows_validate(1ull<<63,2,1)==0&&c::last_status()==c::Mf59Status::InvalidOutput,"wrapped zero product rejects");
  ck(c::blood_prompt_moe_rows_validate(1ull<<62,2,4)==0&&c::last_status()==c::Mf59Status::InvalidOutput,"second multiply overflow rejects");
  ck(c::blood_prompt_moe_fixed_bytes_validate(1,UINT64_MAX-511,0,1,0)==0&&c::last_status()==c::Mf59Status::InvalidOutput,"fixed add overflow rejects");
  ck(c::call_count()==n,"invalid arithmetic no successful dispatch");}
 if(fake){
  const int expected[]={0,9,9,5,2,8,8,7,9,8,8};
  for(int f=1;f<=10;f++){
   SetEnvironmentVariableA("MF5759_TEST_FAULT",std::to_string(f).c_str());
   auto a0=a::call_count(),b0=b::call_count(),c0=c::call_count();
   a::blood_geometry_validate(3,8,3);b::blood_max_slots_validate(0);c::blood_ring_slot_validate(5);
   ck((int)a::last_status()==expected[f]&&(int)b::last_status()==expected[f]&&(int)c::last_status()==expected[f],"typed ABI fault all 3");
   ck(a::call_count()==a0&&b::call_count()==b0&&c::call_count()==c0,"fault count unchanged");
   std::vector<g::ExpertLayer> e;ck(use("# experts v7\n0 2 2 0 16 2\n",e)&&e.size()==1,"actual parser stock on typed failure");
   fixture_built=true;g::Pack p;p.geo.n_embd=64;p.geo.n_ff_exp=8;p.geo.n_used=4;p.experts={{2,2,0,64},{3,2,64,64}};
   ck(!g::prompt_moe_usable(p),"actual eligibility stock on typed failure");
   SetEnvironmentVariableA("MF5759_TEST_FAULT",nullptr);
   ck(c::blood_ring_slot_validate(5)==1&&c::last_status()==c::Mf59Status::Ok,"registered fault recovers");
  }
 }
 std::cout<<"MF57_59_ACTUAL_CPU "<<mode<<" checks="<<cases<<" failures="<<failures<<" calls="<<a::call_count()<<"/"<<b::call_count()<<"/"<<c::call_count()<<"\n";
 return failures?1:0;
}


