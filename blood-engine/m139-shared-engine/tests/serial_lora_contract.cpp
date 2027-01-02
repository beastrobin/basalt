#include "serial_lora.hpp"
#include <cassert>
#include <iostream>
#include <stdexcept>
using namespace basalt::bridge::serial_lora;
struct Owner{bool base=true,known=true,decode_only=false; uint64_t base_id=0,named_id=79,actual=0; std::vector<uint64_t> events; uint64_t adapter_id(const std::string& name,bool& ok)const {ok=name.empty()?base:known&&name=="test-1";return name.empty()?base_id:named_id;}bool adapter_decode_only(uint64_t id)const {assert(id==named_id);return decode_only;}void set_adapter(uint64_t id){actual=id;events.push_back(id);}};
int main(){unsigned n=0;auto ck=[&](bool b){++n;assert(b);};Config c;ck(config("test-1","D:/synthetic/only.gguf",c));ck(c.path=="D:\\synthetic\\only.gguf");ck(c.name=="test-1");auto ns=named(c);ck(ns.size()==1&&ns[0].files.size()==1&&ns[0].name==c.name&&ns[0].files[0].path==c.path&&!ns[0].decode_only);
for(std::string p:{"http://a.gguf","../test.gguf","C:bad.gguf","\\\\host\\a.gguf","D:/../x.gguf","D:/x//a.gguf","D:/x./a.gguf","D:/x /a.gguf","D:/x.gguf:stream","D:/x?.gguf","D:/x.txt","D:/x.gguf/","D:/./x.gguf"})ck(!config("test-1",p,c));
for(std::string s:{"","bad.name","a/b","../bad","a b","qwen4-nvfp4-blood-chat"})ck(!config(s,"D:/synthetic/only.gguf",c));
ck(config("test-1","D:/synthetic/only.gguf",c));Owner o;Registry r;uint64_t id=123;ck(!r.select(0,id));ck(id==123);ck(r.bind(o,c));ck(r.select(0,id)&&id==0);ck(r.select(1,id)&&id==79);ck(!r.select(-1,id));ck(!r.select(2,id));
for(int i=0;i<10;++i){Lease<Owner> lease(o);ck(lease.begin(r,i%2));ck(o.actual==(i%2?79:0));ck(!lease.begin(r,1));lease.end();ck(o.actual==0);lease.end();ck(o.events.size()==size_t(i+1)*2);}
{Lease<Owner> lease(o);ck(!lease.begin(r,2));ck(o.events.size()==20);}try{Lease<Owner> lease(o);ck(lease.begin(r,1));ck(o.actual==79);throw std::runtime_error("synthetic");}catch(...){ck(o.actual==0);}ck(o.events.size()==22);
o.known=false;ck(!r.bind(o,c));ck(!r.select(1,id));o.known=true;o.decode_only=true;ck(!r.bind(o,c));o.decode_only=false;o.base=false;ck(!r.bind(o,c));o.base=true;o.base_id=2;ck(!r.bind(o,c));o.base_id=0;o.named_id=0;ck(!r.bind(o,c));
std::cout<<n<<" actual shared host config/bind/selection/lease checks passed\n";}
