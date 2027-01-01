#include "basalt/program/tokenizer.hpp"
#include "basalt/program/json_scan.hpp"
#include "basalt/program/qwen_forms.hpp"
#include "basalt/core/m316_blood_merge_table.hpp"
#include "basalt/core/m317_blood_vocab_unspell.hpp"
#include <windows.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <thread>
#include <vector>
#include <array>
using basalt::program::Tokenizer;
namespace m316=basalt::core::m316;
namespace m317=basalt::core::m317;
using basalt::core::tokenizer_blood::Status;
static int checks=0;
void ck(bool b){++checks;if(!b){printf("FAIL check=%d m316=%d m317=%d\n",checks,(int)m316::last_status(),(int)m317::last_status());std::abort();}}
void gates(bool a,bool b){_putenv_s("BLOOD_M316_MERGE_TABLE",a?"1":"0");_putenv_s("BLOOD_M317_VOCAB_UNSPELL",b?"1":"0");}
void whole(const char*,size_t n,std::vector<size_t>& e){e.clear();if(n)e.push_back(n);}
std::string read(const char* p){std::ifstream f(p,std::ios::binary);return {std::istreambuf_iterator<char>(f),{}};}
void compare(Tokenizer& a,Tokenizer& b,const std::vector<std::string>& texts){
    ck(a.vocab_size()==b.vocab_size());
    for(const auto& t:texts)for(bool special:{false,true}){
        std::vector<int32_t>x,y;std::string ea,eb;
        bool ax=a.encode(t,special,{},{},x,ea),by=b.encode(t,special,{},{},y,eb);
        ck(ax==by&&ea==eb&&x==y);
        for(auto id:x)ck(a.token_bytes(id)==b.token_bytes(id));
    }
}
void load_pair(const std::string& v,const std::string& merges,const std::string& ty,bool ignore,
               bool expected316,bool expected317,const std::vector<std::string>& texts){
    Tokenizer off,on;off.set_pretokenize(whole);on.set_pretokenize(whole);
    off.set_ignore_merges(ignore);on.set_ignore_merges(ignore);
    std::string ea,eb;
    gates(false,false);auto ca=m316::m316_calls(),cb=m317::m317_calls();
    bool a=off.load(v,merges,ty,ea);
    ck(m316::m316_calls()==ca&&m317::m317_calls()==cb);
    gates(true,true);bool b=on.load(v,merges,ty,eb);
    ck(a&&b&&ea==eb);
    ck(m316::m316_calls()-ca==uint64_t(expected316&&a)&&m317::m317_calls()-cb==uint64_t(expected317&&a));
    if(a)compare(off,on,texts);
}
void real_sections(const char* vp,const char* mp,const char* tp){
    auto v=read(vp),m=read(mp),ty=read(tp);ck(!v.empty()&&!m.empty()&&!ty.empty());
    const std::vector<std::string> texts={"Hello world 0123","\xe4\xbd\xa0\xe5\xa5\xbd tokenizer","emoji \xf0\x9f\x98\x80 cafe\xcc\x81","tab\there\nCRLF\r\n","quote \" brace {} slash \\","<|im_start|>user\nhello<|im_end|>","\xff\xfe stray \xe2\x28\xa1 \xf0\x9f\x98"};
    for(bool ignore:{true,false}){
        Tokenizer off,on;off.set_pretokenize(basalt::program::tokenizer::pretok_qwen35);on.set_pretokenize(basalt::program::tokenizer::pretok_qwen35);
        off.set_ignore_merges(ignore);on.set_ignore_merges(ignore);std::string err;
        gates(false,false);auto ca=m316::m316_calls(),cb=m317::m317_calls();ck(off.load(v,m,ty,err));
        gates(true,true);ck(on.load(v,m,ty,err));
        ck(m316::m316_calls()-ca==1&&m317::m317_calls()-cb==1);
        compare(off,on,texts);
        printf("QWEN seven classes plain/chat14 exact, ignore_merges=%d consumed316=1/317=1\n",ignore);
    }
}
void raw_tests(){
    auto h=GetModuleHandleW(L"blood_m193.dll");ck(h!=nullptr);
    using Fn=uint64_t(*)(uint8_t*,size_t,uint8_t*,size_t,uint8_t*,size_t);
    auto f316=reinterpret_cast<Fn>(GetProcAddress(h,"m316_merge_table_plan_v2"));
    auto f317=reinterpret_cast<Fn>(GetProcAddress(h,"m317_vocab_unspell_v2"));
    auto enter=reinterpret_cast<int32_t(*)()>(GetProcAddress(h,"blood_thread_enter"));
    auto leave=reinterpret_cast<void(*)()>(GetProcAddress(h,"blood_thread_leave"));
    ck(f316&&f317&&enter&&leave&&enter()==0);
    ck(!GetProcAddress(h,"m316_merge_table_plan")&&!GetProcAddress(h,"m317_vocab_unspell"));
    using basalt::core::tokenizer_blood::rd;using basalt::core::tokenizer_blood::wr;
    std::vector<uint8_t> x(16+2*24),y(32+1024*8+2*32),err(64);
    wr(x.data(),0,2);wr(x.data(),8,2);for(size_t i=0;i<2;++i){wr(x.data(),16+i*24,0);wr(x.data(),24+i*24,1);wr(x.data(),32+i*24,2+i);}
    auto a=[&](size_t ni,size_t no){return f316(x.data(),ni,y.data(),no,err.data(),err.size());};
    ck(a(x.size(),y.size())==0&&rd(y.data(),24)==31603&&rd(y.data(),8)==1024);
    ck(rd(y.data(),32+1024*8)==rd(y.data(),32+1024*8+32));
    ck(a(7,y.size())!=0);ck(a(x.size()-1,y.size())!=0&&rd(y.data(),24)==0);ck(a(x.size(),y.size()-1)!=0);
    wr(x.data(),0,UINT64_MAX);ck(a(x.size(),y.size())!=0);wr(x.data(),0,1);ck(a(x.size(),y.size())!=0);
    wr(x.data(),0,2);wr(x.data(),16,UINT64_MAX);ck(a(x.size(),y.size())!=0);
    x.assign(16+2*32+3,0);y.assign(32+2*32+3*4+64,0);
    wr(x.data(),0,2);wr(x.data(),8,3);
    wr(x.data(),16,0);wr(x.data(),24,1);wr(x.data(),32,0);wr(x.data(),40,0);
    wr(x.data(),48,1);wr(x.data(),56,2);wr(x.data(),64,2);wr(x.data(),72,3);
    std::memcpy(x.data()+80,"abc",3);
    auto b=[&](size_t ni,size_t no){return f317(x.data(),ni,y.data(),no,err.data(),err.size());};
    ck(b(x.size(),y.size())==0&&rd(y.data(),24)==31703&&rd(y.data(),16)==2);
    ck(rd(y.data(),32)==0&&rd(y.data(),40)==1&&rd(y.data(),64)==1&&rd(y.data(),72)==2);
    ck(b(8,y.size())!=0);ck(b(x.size()-1,y.size())!=0&&rd(y.data(),24)==0);ck(b(x.size(),y.size()-1)!=0);
    wr(x.data(),8,UINT64_MAX);ck(b(x.size(),y.size())!=0);wr(x.data(),8,3);wr(x.data(),48,0);ck(b(x.size(),y.size())!=0);
    wr(x.data(),48,1);wr(x.data(),56,UINT64_MAX);ck(b(x.size(),y.size())!=0);wr(x.data(),56,2);wr(x.data(),64,UINT64_MAX);ck(b(x.size(),y.size())!=0);
    wr(x.data(),64,2);wr(x.data(),72,128);ck(b(x.size(),y.size())!=0);
    leave();
}
int main(int argc,char**argv){
    std::string mode=argc>1?argv[1]:"real";
    // Exact lexical integer limits before any token-id narrowing/allocation.
    for(const auto& test:std::vector<std::pair<std::string,bool>>{{"0",true},{"2147483647",true},{"9223372036854775807",true},{"9223372036854775808",false},{"18446744073709551616",false},{"-1",false}}){
        basalt::program::json::Scan scan{test.first};int64_t v=0;
        ck(scan.integer(v)==test.second);
        if(test.second)ck(v==std::stoll(test.first));
    }
    if(argc==4){real_sections(argv[1],argv[2],argv[3]);printf("PASS %d real tokenizer checks\n",checks);return 0;}
    bool fault316=mode.rfind("316",0)==0||mode=="rc"||mode=="native"||mode=="thread"||mode=="trap"||mode=="missing"||mode=="compile";
    bool fault317=mode.rfind("317",0)==0||mode=="rc"||mode=="native"||mode=="thread"||mode=="trap"||mode=="missing"||mode=="compile";
    if(mode=="real"){
        gates(true,true);std::atomic<int> bad{0};std::thread ts[8];
        for(auto& t:ts)t=std::thread([&]{for(int i=0;i<20;++i){
            m316::Result a;m317::Result b;
            if(!m316::merge_table_plan(2,{{0,1,2},{0,1,3}},a)||a.ranks.size()!=2||a.ranks[0].slot!=a.ranks[1].slot||
               !m317::vocab_unspell_plan("abc",{{0,1,0,0},{1,2,2,3}},b)||b.max_id!=2||m316::last_status()!=Status::Ok||m317::last_status()!=Status::Ok)++bad;
        }});
        for(auto& t:ts)t.join();ck(bad==0&&m316::m316_calls()==0&&m317::m317_calls()==0); // direct plan isn't consumption
        raw_tests();
        m316::Result bad316;m317::Result bad317;
        ck(!m316::merge_table_plan(UINT64_MAX,{},bad316)&&m316::last_status()==Status::Unsupported&&!bad316.ok);
        ck(!m316::merge_table_plan(1,{{-1,1,2}},bad316)&&m316::last_status()==Status::Unsupported);
        ck(!m317::vocab_unspell_plan("abc",{{0,1,0,0},{0,2,1,0}},bad317)&&m317::last_status()==Status::Unsupported);
        ck(!m317::vocab_unspell_plan("abc",{{0,UINT64_MAX,0,0}},bad317)&&m317::last_status()==Status::Unsupported);
        ck(!m317::vocab_unspell_plan("a",{{0,1,0,128}},bad317)&&m317::last_status()==Status::Unsupported);
    }
    const std::string v=R"({"a":0,"b":1,"ab":2,"c":3,"abc":4,"<S>":5,"<T>":6,"\u0120":7})",ty="[0,0,0,0,0,3,4,255]";
    for(bool ignore:{false,true})
        load_pair(v,"a b\na b\nab c\n",ty,ignore,!fault316,!fault317,{"abcab","a b","<S>abc<T>","abcabc"});
    // Aliased ids, malformed UTF8 text retained by stock, repeated special literal.
    const std::string alias=std::string("{\"a\":0,\"b\":0,\"<S>\":1,\"<T>\":1,\"")+char(0xff)+"\":2}";
    load_pair(alias,"","[0,3,0]",true,!fault316,!fault317,{"b","<S>","<T>",std::string(1,char(0xff))});
    for(const std::string bad:{R"({"a":-1})",R"({"a":2147483648})",R"({"a":18446744073709551616})"}){
        Tokenizer off,on;off.set_pretokenize(whole);on.set_pretokenize(whole);std::string a,b;
        gates(false,false);ck(!off.load(bad,"","[]",a));gates(true,true);ck(!on.load(bad,"","[]",b)&&a==b);
    }
    if(mode!="real"&&mode!="compile"){
        gates(true,true);
        m316::Result a;m317::Result b;
        if(fault316)ck(!m316::merge_table_plan(1,{{0,1,2}},a));
        if(fault317)ck(!m317::vocab_unspell_plan("a",{{0,1,0,0}},b));
        Status want=mode=="missing"?Status::DllFail:mode=="thread"?Status::ThreadFail:mode=="native"||mode=="trap"?Status::Trap:mode=="rc"?Status::BloodErr:Status::BadPlan;
        if(fault316)ck(m316::last_status()==want);
        if(fault317)ck(m317::last_status()==want);
    }
    printf("M316317 v2 %s PASS %d actual consumer/raw checks consumed316=%llu consumed317=%llu\n",mode.c_str(),checks,(unsigned long long)m316::m316_calls(),(unsigned long long)m317::m317_calls());
}
