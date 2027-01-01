#include "basalt/program/tokenizer.hpp"
#include "basalt/program/qwen_forms.hpp"
#include "basalt/core/m324_blood_merges_parse.hpp"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>
using basalt::program::Tokenizer;
void whole(const char*,size_t n,std::vector<size_t>& e){e.clear();if(n)e.push_back(n);}
struct R{bool ok;std::string err;std::vector<int32_t> ids;uint64_t calls;};
R load(const std::string& v,const std::string& m,const std::string& types,bool on){
 _putenv_s("BLOOD_M324_MERGES_PARSE",on?"1":"0");const auto before=basalt::core::m324::m324_calls();
 Tokenizer t;t.set_pretokenize(whole);R r{};r.ok=t.load(v,m,types,r.err);
 if(r.ok&&!t.encode("abcabc",false,{},{},r.ids,r.err))r.ok=false;
 r.calls=basalt::core::m324::m324_calls()-before;return r;
}
std::string read(const char* p){std::ifstream f(p,std::ios::binary);return {std::istreambuf_iterator<char>(f),{}};}
int main(int argc,char** argv){
 if(argc==4){ // actual tokenizer sections, no model weights
  auto v=read(argv[1]),m=read(argv[2]),ty=read(argv[3]);if(v.empty()||m.empty()||ty.empty())return 2;
  Tokenizer off,on;off.set_pretokenize(basalt::program::tokenizer::pretok_qwen35);on.set_pretokenize(basalt::program::tokenizer::pretok_qwen35);
  off.set_ignore_merges(true);on.set_ignore_merges(true);std::string err;
  _putenv_s("BLOOD_M324_MERGES_PARSE","0");_putenv_s("BLOOD_M316_MERGE_TABLE","0");_putenv_s("BLOOD_M317_VOCAB_UNSPELL","0");
  if(!off.load(v,m,ty,err)){printf("stock fail %s\n",err.c_str());return 2;}
  _putenv_s("BLOOD_M324_MERGES_PARSE","1");_putenv_s("BLOOD_M316_MERGE_TABLE","1");_putenv_s("BLOOD_M317_VOCAB_UNSPELL","1");
  if(!on.load(v,m,ty,err)){printf("blood fail %s\n",err.c_str());return 2;}
  std::vector<std::string> texts={"Hello world 0123","\xe4\xbd\xa0\xe5\xa5\xbd tokenizer","emoji \xf0\x9f\x98\x80 cafe\xcc\x81","tab\there\nCRLF\r\n","quote \" brace {} slash \\","<|im_start|>user\nhello<|im_end|>","\xff\xfe stray \xe2\x28\xa1 \xf0\x9f\x98"};
  int checks=0;for(auto& text:texts){for(bool special:{false,true}){
   std::vector<int32_t> a,b;std::string x,y;if(!off.encode(text,special,{},{},a,err)||!on.encode(text,special,{},{},b,err)||a!=b)return 3;
   // The stock decoder returns token bytes; compare the complete ordered result.
   for(auto id:a) if(off.token_bytes(id)!=on.token_bytes(id))return 4;
   ++checks;
  }}
  printf("QWEN actual sections classes=7 plain/chat=%d m324_calls=%llu\n",checks,(unsigned long long)basalt::core::m324::m324_calls());
  return basalt::core::m324::m324_calls()!=1;
 }
 bool genuine=argc==2&&std::string(argv[1])=="real";
 const std::string v=R"({"a":0,"b":1,"c":2,"ab":3,"bc":4,"abc":5})",ty="[0,0,0,0,0,0]";
 std::vector<std::pair<std::string,bool>> cases={{"a b\nb c\nab c\n",true},{"a b\nb c\nab c",true},{"a b\r\nb c\r\nab c\r\n",true},{"",true},{"a b\na b\n",true},{"a b\nnot_a_pair\n",false},{"a b\na z\n",false},{"not_a_pair\n",false},{"a b\n\n",false},{"a  b\n",false},{std::string(2000,'a')+" b\n",false},{std::string("a b\n")+std::string("\xc3")+" z\n",false}};
 if(!genuine)cases={{"a b\n",true}};
 for(size_t i=0;i<cases.size();++i){
  const auto& [m,ok]=cases[i];auto a=load(v,m,ty,false),b=load(v,m,ty,true);
  const auto want=genuine&&ok?1u:0u;
  if(a.ok!=b.ok||a.err!=b.err||a.ids!=b.ids||b.calls!=want||a.calls){printf("FAIL case=%zu off=%d on=%d calls=%llu err=%s/%s\n",i,a.ok,b.ok,(unsigned long long)b.calls,a.err.c_str(),b.err.c_str());return 1;}
  printf("case=%zu ok=%d calls=%llu\n",i,a.ok,(unsigned long long)b.calls);
 }
 printf("ACTUAL_TOKENIZER cases=%zu PASS\n",cases.size());return 0;
}
