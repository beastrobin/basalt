import pathlib,sys
w=pathlib.Path(sys.argv[1]); out=pathlib.Path(sys.argv[2])
def extract(rev):
 s=(w/"src/core/loader.cpp").read_text(encoding="utf-8")
 def f(name):
  p=s.index(name); b=s.index("{",p); d=1;i=b+1
  while d:
   if s[i]=="{":d+=1
   elif s[i]=="}":d-=1
   i+=1
  return s[p:i]
 return "\n".join(f(name) for name in ["void free_staging()", "void free_out_staging()", "bool staging(int n,"])
head=r'''
#include "basalt/core/m321_blood_loader_staging.hpp"
#include <algorithm>
#include <vector>
#include <memory>
#include <unordered_map>
#include <cstdlib>
#include <cstdio>
#include <string>
#include <cstdint>
using namespace basalt::core;
namespace basalt::log { template<class... T> void warn(T...){} }
namespace platform { std::string commit_headroom_note(){return "";} }
constexpr uint64_t kAlign=4096;
struct Slot { uint8_t *raw_alloc=nullptr,*raw=nullptr,*out_alloc=nullptr,*out=nullptr; };
struct Worker { Slot slot[2]; };
struct State {
 bool pinned=false,pinned_unavailable=false;uint64_t cap=0,out_cap=0;
 std::vector<std::unique_ptr<Worker>> workers;
 struct Allocation { bool pinned; uint64_t bytes; }; std::unordered_map<uint8_t*,Allocation> live;
 int bad=0,pin_attempt=0,fail_pin=0; bool fail_page=false; uint64_t alloc_count=0,release_count=0;
 bool alloc(uint8_t*& alloc,uint8_t*& aligned,uint64_t bytes){
  if((pinned && ++pin_attempt==fail_pin)||(!pinned&&fail_page))return false;
  alloc=new uint8_t[1];aligned=alloc;live[alloc]={pinned,bytes};++alloc_count;return true;
 }
 void release(uint8_t* p){if(!p)return;auto it=live.find(p);if(it==live.end()||it->second.pinned!=pinned){++bad;return;} live.erase(it);delete[] p;++release_count;}
'''
tail=r'''
};
int main(int argc,char** argv){
 std::string err;int failures=0;
 auto ck=[&](bool b,const char* n){if(!b){printf("FAIL %s\n",n);++failures;}};
 auto report=[&](const char* n,State& s){printf("%s cap=%llu out=%llu workers=%zu pinned=%d unavailable=%d live=%zu alloc=%llu release=%llu bad=%d\n",n,(unsigned long long)s.cap,(unsigned long long)s.out_cap,s.workers.size(),s.pinned,s.pinned_unavailable,s.live.size(),(unsigned long long)s.alloc_count,(unsigned long long)s.release_count,s.bad);};
 {State s;ck(s.staging(8,65536,32768,false,err),"initial");ck(s.staging(1,4096,0,true,err),"pin shrink");report("pin_shrink",s);ck(s.cap==4096&&s.out_cap==0&&s.workers.size()==1&&s.pinned&&s.live.size()==2&&s.live.at(s.workers[0]->slot[0].raw).bytes==12288&&!s.bad,"pin shrink state");s.free_staging();ck(s.live.empty()&&!s.bad,"cleanup");}
 {State s;ck(s.staging(8,65536,32768,false,err),"initial");ck(s.staging(1,131072,0,false,err),"raw grow");report("raw_grow",s);ck(s.cap==131072&&s.out_cap==0&&s.workers.size()==1&&s.live.size()==2&&s.live.at(s.workers[0]->slot[0].raw).bytes==139264&&!s.bad,"raw grow state");s.free_staging();ck(s.live.empty()&&!s.bad,"cleanup");}
 {State s;ck(s.staging(2,65536,32768,false,err),"initial");auto raw=s.workers[0]->slot[0].raw;ck(s.staging(1,4096,65536,false,err),"conversion grow");report("conversion_grow",s);ck(s.workers[0]->slot[0].raw==raw&&s.cap==65536&&s.out_cap==65536&&s.workers.size()==2&&s.live.size()==8&&!s.bad,"conversion state");s.free_staging();ck(s.live.empty()&&!s.bad,"cleanup");}
 {State s;s.fail_pin=2;ck(s.staging(3,65536,32768,true,err),"pin fail fallback");report("pin_fallback",s);ck(!s.pinned&&s.pinned_unavailable&&s.live.size()==12&&s.workers.size()==3&&!s.bad,"fallback state");s.free_staging();ck(s.live.empty()&&!s.bad,"cleanup");}
 {State s;ck(s.staging(2,65536,32768,true,err),"pinned initial");auto raw=s.workers[0]->slot[0].raw;auto ac=s.alloc_count;ck(s.staging(1,4096,0,false,err),"already-sized");ck(s.alloc_count==ac&&s.workers[0]->slot[0].raw==raw,"no unnecessary allocation");ck(s.staging(1,131072,0,false,err),"pinned grow keeps pinning when caller asks pageable");report("pinned_grow",s);ck(s.pinned&&s.cap==131072&&s.out_cap==0&&s.workers.size()==1&&s.live.size()==2&&!s.bad,"pinned grow");s.free_staging();ck(s.live.empty()&&!s.bad,"cleanup");}
 {State s;s.fail_pin=2;s.fail_page=true;ck(!s.staging(3,65536,32768,true,err),"both allocator paths fail");report("both_fail",s);ck(s.live.empty()&&s.workers.empty()&&!s.bad&&s.pinned_unavailable,"terminal failure cleanup");}
 printf("checks failures=%d calls=%llu'\n",failures,(unsigned long long)m321::m321_calls());if(argc>1 && m321::m321_calls()!=std::strtoull(argv[1],nullptr,10))++failures;return failures!=0;
}
'''
for name,rev in [("candidate","candidate")]:
 (out/(name+".cpp")).write_text(head+extract(rev)+tail,encoding="utf-8")
