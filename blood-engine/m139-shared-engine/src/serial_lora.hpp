#pragma once
// One explicit local GGUF LoRA, named beside base. No implicit default,
// decode-only, stacking, draft, peer, shared or multi-slot route.
#include <basalt/adapter/adapter.hpp>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>
#include <utility>

namespace basalt::bridge::serial_lora {
struct Config { std::string name, path; };
inline bool name_ok(std::string_view s) {
    if(s.empty()||s.size()>64||s=="qwen4-nvfp4-blood-chat")return false;
    for(unsigned char c:s)if(!((c>='a'&&c<='z')||(c>='A'&&c<='Z')||(c>='0'&&c<='9')||c=='_'||c=='-'))return false;
    return s!="."&&s!="..";
}
inline bool config(std::string_view name,std::string_view path,Config& out) {
    if(!name_ok(name)||path.size()<9||path.size()>2047||!((path[0]>='A'&&path[0]<='Z')||(path[0]>='a'&&path[0]<='z'))||path[1]!=':'||(path[2]!='/'&&path[2]!='\\'))return false;
    std::string p(path);for(size_t i=3;i<p.size();++i){const unsigned char c=p[i];if(c<32||c==127||c==':'||c=='?'||c=='*'||c=='<'||c=='>'||c=='|'||c=='"')return false;if(p[i]=='/')p[i]='\\';}p[2]='\\';
    size_t begin=3;for(size_t i=3;i<=p.size();++i)if(i==p.size()||p[i]=='\\'){
        const auto seg=std::string_view(p).substr(begin,i-begin);if(seg.empty()||seg=="."||seg==".."||seg.back()=='.'||seg.back()==' ')return false;begin=i+1;
    }
    const auto ext=std::string_view(p).substr(p.size()-5);if(ext!=".gguf"&&ext!=".GGUF")return false;
    out={std::string(name),std::move(p)};return true;
}
inline std::vector<basalt::adapter::Named> named(const Config& c) {
    basalt::adapter::File f;f.path=c.path;basalt::adapter::Named a;a.name=c.name;a.files.push_back(std::move(f));return {std::move(a)};
}
struct Registry {
    uint64_t named_id=0;
    bool ready=false;
    template<class Session>bool bind(Session& s,const Config& c){
        bool base_known=false,known=false;const auto base=s.adapter_id("",base_known);const auto id=s.adapter_id(c.name,known);
        ready=base_known&&base==0&&known&&id!=0&&!s.adapter_decode_only(id);named_id=ready?id:0;return ready;
    }
    bool select(int choice,uint64_t& id) const {if(!ready||(choice!=0&&choice!=1))return false;id=choice?named_id:0;return true;}
};
// Actual worker uses this same lifetime around its native Session. Base is
// explicitly restored BEFORE publishing terminal; destruction is only the
// exception/quit safety fallback, never a substitute for that ordering.
template<class Session>struct Lease {
    Session* session=nullptr;
    explicit Lease(Session& s):session(&s){}
    Lease(const Lease&)=delete;Lease& operator=(const Lease&)=delete;
    bool active=false;
    bool begin(const Registry& r,int choice){uint64_t id=0;if(active||!r.select(choice,id))return false;session->set_adapter(id);active=true;return true;}
    void end(){if(active){session->set_adapter(0);active=false;}}
    ~Lease(){end();}
};
}
