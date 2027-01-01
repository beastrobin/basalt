// The actual extracted C++ owner and untouched baseline methods run over
// controlled CPU operations. Compare return/error/state and ordered device,
// reclaim, loan, prompt and backing side effects; never load a real model.
#include "basalt/core/mf_mistral_kv_owner.hpp"
#include "models/mistral5/kv_ensure.hpp"
#include "models/mistral5/idle_kv_recycle.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>
#include <random>
#include <tuple>
#include <utility>
#include <cstdint>
#include <atomic>
#include <thread>
#include <windows.h>
namespace basalt::models::mistral5 {
using U=uint64_t;
struct Config {
    bool tp=false, host=false, known=true, homes=false, frozen=false, partial=true, loan=false;
    bool claim=false, release_ok=true, end_ok=true, sync_ok=true, prompt_ok=true, restore_ok=true, lend_ok=true, reclaim_ok=true;
    int slots=4, host_reclaims=0, idle_reclaims=0, pool_reclaims=0;
    int64_t context=128, backed=0, physical=0, valid=0, ext=32;
    U ram=1000, pool=1000, floor=10, room=100, copies=0, forced_growth=0;
    bool usable=true, stale=true, idle=false;
    // 0 success, 1 device pressure, 2 pool pressure, 3 unusable map, 4 host OOM
    std::vector<int> backs{0};
};
struct Run {
    Config c;
    size_t attempt=0;
    std::vector<std::string> events;
    void note(const std::string& s){events.push_back(s);}
};
static thread_local Run* run=nullptr;
}
namespace basalt {
namespace log {inline void warn(const char*,const char*,const char*){models::mistral5::run->note("warn");}}
namespace platform { inline uint64_t ram_budget(bool* known,bool){auto& c=models::mistral5::run->c;*known=c.known;return c.ram;} }
namespace core {
struct Pool {uint64_t free(){return models::mistral5::run->c.pool;}};
struct SharedKvPool {std::mutex mu;Pool pool;};
struct ExpertTier {
    int main_card_homes(){return models::mistral5::run->c.homes?1:0;}
    bool frozen(){return models::mistral5::run->c.frozen;}
    bool partial_lend(){return models::mistral5::run->c.partial;}
    int64_t mapped_ext(){return models::mistral5::run->c.ext;}
    uint64_t free_floor(){return models::mistral5::run->c.floor;}
    void shrink(){models::mistral5::run->note("shrink");}
    bool lend(uint64_t bytes){auto& r=*models::mistral5::run;r.note("lend:"+std::to_string(bytes));return r.c.lend_ok;}
    bool reclaim(std::string&){auto& r=*models::mistral5::run;r.note("tier_reclaim");return r.c.reclaim_ok;}
    void lend_all(){models::mistral5::run->note("lend_all");}
    void settle(){models::mistral5::run->note("settle");}
};
inline int gpu_mem_info(size_t* f,size_t* t){*f=1024;*t=2048;return 0;}
}
}
constexpr int cudaSuccess=0;
int cudaStreamSynchronize(int){using namespace basalt::models::mistral5;run->note("sync");return run->c.sync_ok?0:1;}
int cudaGetLastError(){return 0;}
namespace basalt::models::mistral5 {
struct Pk {
    bool host_oom=false;
    int64_t backed(){return run->c.physical;}
    U backing(){return U(run->c.physical)*4;}
    U growth(int64_t positions){return run->c.forced_growth?run->c.forced_growth:U(std::max<int64_t>(positions-run->c.physical,0))*4;}
    U host_growth(int64_t positions){return growth(positions);}
    bool usable(){return run->c.usable;}
    bool host_out_of_memory(){return host_oom;}
    bool back(int64_t positions,core::SharedKvPool&,int,bool& short_pool,std::string& e,U keep){
        run->note("back:"+std::to_string(positions)+":"+std::to_string(keep));
        int result=run->attempt<run->c.backs.size()?run->c.backs[run->attempt]:0;
        ++run->attempt;host_oom=result==4;short_pool=result==2;
        if(result==0){run->c.physical=positions;return true;}
        if(result==2)run->c.pool=0;
        if(result==3)run->c.usable=false;
        e="map failure";return false;
    }
    void trim(int64_t p,core::SharedKvPool&){run->note("trim:"+std::to_string(p));run->c.physical=p;}
};
struct Experts {
    U copy_bytes(){return run->c.copies;}
    bool release_copies(int,std::string&){run->note("release_copies");if(run->c.release_ok)run->c.copies=0;return run->c.release_ok;}
    bool prompt_begin(int,std::string&){run->note("prompt_begin");return run->c.prompt_ok;}
    void rearm_copies(){run->note("rearm_copies");}
};
struct Prompt {
    bool restore_tier(int,std::string&){run->note("restore");return run->c.restore_ok;}
};
struct Model {
    core::SharedKvPool pool_;
    core::ExpertTier tier_;
    Experts ex_;
    std::mutex mu_;
    bool tp2(){return run->c.tp;}
    int64_t context(){return run->c.context;}
    bool claim_idle_kv(void*){run->note("claim");return run->c.claim;}
    bool kv_host_vmm(){return run->c.host;}
    core::SharedKvPool& kv_pool(){return pool_;}
    core::ExpertTier* tier(){return &tier_;}
    U prompt_room(){return run->c.room;}
    Experts* experts(){return &ex_;}
    bool reclaim_idle_kv(void*,U pool,U vram,U keep,bool count){
        run->note("reclaim:"+std::to_string(pool)+":"+std::to_string(vram)+":"+std::to_string(keep)+":"+std::to_string(count));
        auto& c=run->c;
        if(pool==UINT64_MAX){if(c.host_reclaims>0){--c.host_reclaims;c.ram=UINT64_MAX;return true;}return false;}
        if(pool){if(c.pool_reclaims>0){--c.pool_reclaims;c.pool=UINT64_MAX;return true;}return false;}
        if(c.idle_reclaims>0){--c.idle_reclaims;return true;}return false;
    }
    bool vram_loan(){return run->c.loan;}
    int slots(){return run->c.slots;}
    std::mutex& sessions_mu(){return mu_;}
};
struct Session {
    Model m_;Pk pk_;int stream_=1;
    int64_t backed_=0,cells_valid_=0;
    bool stale_=true,idle_kept_=false;
    Prompt prompt_obj;Prompt* prompt_=&prompt_obj;
    explicit Session(const Config& c):backed_(c.backed),cells_valid_(c.valid),stale_(c.stale),idle_kept_(c.idle){}
    bool ensure_tp2(int64_t,bool& refused,std::string&){run->note("tp_ensure");refused=false;return true;}
    void kv_trim_tp2(int64_t){run->note("tp_trim");}
    bool prompt_end(std::string&){run->note("prompt_end");return run->c.end_ok;}
    bool ensure(int64_t,bool&,std::string&,bool*);
    bool ensure_stock(int64_t,bool&,std::string&,bool*);
    void kv_trim(int64_t);
    void kv_trim_stock(int64_t);
};
#include "mistral_kv_actual.inc"
#include "mistral_kv_stock_owner.inc"
struct Outcome {
    bool ok,refused,pressure,stale,idle,usable;
    int64_t backed,valid,physical;U copies;
    std::string err;std::vector<std::string> events;
    bool operator==(const Outcome&) const=default;
};
Outcome one(Config c,int64_t target,bool trim,bool stock){
    Run state{c};run=&state;Session s(c);
    bool refused=false,pressure=false,ok=true;std::string err;
    if(trim){if(stock)s.kv_trim_stock(target);else s.kv_trim(target);}
    else ok=stock?s.ensure_stock(target,refused,err,&pressure):s.ensure(target,refused,err,&pressure);
    return {ok,refused,pressure,s.stale_,s.idle_kept_,state.c.usable,s.backed_,s.cells_valid_,state.c.physical,state.c.copies,err,state.events};
}
}
using namespace basalt::models::mistral5;
static int checks=0;
void ck(bool b){++checks;if(!b){std::printf("FAIL %d\n",checks);std::abort();}}
void parity(Config c,int64_t target,bool trim=false){
    auto before=one(c,target,trim,true);auto after=one(c,target,trim,false);
    if(before!=after){
        std::printf("DIFF trim=%d target=%lld stock ok=%d new=%d\n",trim,(long long)target,before.ok,after.ok);
        for(auto& v:before.events)std::printf("stock %s\n",v.c_str());
        for(auto& v:after.events)std::printf("new %s\n",v.c_str());
    }
    ck(before==after);
}
int main(int argc,char** argv){
    using namespace basalt::core::mf_mistral_kv;
    std::setvbuf(stdout,nullptr,_IONBF,0);
    const bool real=argc>1&&std::string(argv[1])=="real";
    _putenv_s("BLOOD_MF_MISTRAL_KV_OWNER","1");
    for(bool homes:{false,true})for(bool frozen:{false,true})for(bool partial:{false,true})
      for(bool host:{false,true})for(bool loan:{false,true})for(int copies:{0,32}) {
        Config c;c.homes=homes;c.frozen=frozen;c.partial=partial;c.host=host;c.loan=loan;c.copies=copies;
        for(int failure:{1,2,3,4}){
            c.backs={failure,1,1,1,1,0};parity(c,12);
        }
        c.backs={1,1,1,1,1,0};c.lend_ok=false;parity(c,12);
        c.host=true;c.ram=1;c.host_reclaims=1;parity(c,12);
        c.host_reclaims=0;parity(c,12);
        c.ram=1000;c.pool=1;c.pool_reclaims=1;parity(c,12);
        c.pool_reclaims=0;parity(c,12);
    }
    // Every trim branch, including inactive, promised loan, usable multi-slot,
    // single slot, partial trim, clamped zero and TP2 bypass.
    for(bool tp:{false,true})for(bool loan:{false,true})for(bool usable:{false,true})
      for(bool stale:{false,true})for(int slots:{1,4})for(int64_t target:{-1,0,1,11,12,13}){
        Config c;c.tp=tp;c.loan=loan;c.usable=usable;c.stale=stale;c.slots=slots;
        c.backed=12;c.physical=12;c.valid=9;parity(c,target,true);
    }
    std::mt19937 gen(7101);
    for(int k=0;k<600;++k){
        Config c;c.host=gen()%2;c.known=gen()%2;c.homes=gen()%2;c.frozen=gen()%2;c.partial=gen()%2;
        c.claim=gen()%2;c.physical=c.claim?1:0;c.host_reclaims=gen()%2;c.idle_reclaims=gen()%2;c.pool_reclaims=gen()%2;
        c.release_ok=gen()%2;c.end_ok=gen()%2;c.sync_ok=gen()%2;c.prompt_ok=gen()%2;c.restore_ok=gen()%2;
        c.lend_ok=gen()%2;c.reclaim_ok=gen()%2;c.ram=gen()%2?1000:1;c.pool=gen()%2?1000:1;
        c.floor=gen()%100;c.room=gen()%200;c.copies=gen()%100;c.ext=int64_t(gen()%100)-10;
        c.backs={int(gen()%5),int(gen()%5),1,1,0};
        parity(c,int64_t(gen()%150));
    }
    // Overflow: deliberate malformed-domain hardening in both ON and native fallback.
    // Do not call map/lend with wrapped bytes. Prior native reference would wrap.
    Config c;c.floor=UINT64_MAX;c.room=20;c.ext=0;c.copies=0;
    auto x=one(c,8,false,false);
    ck(!x.ok&&!x.refused&&x.err=="KV reserve arithmetic exceeds the byte domain"&&
        x.events==std::vector<std::string>{"claim"});
    c=Config{};c.floor=0;c.room=8;c.ext=0;c.copies=0;c.forced_growth=UINT64_MAX;
    c.pool=UINT64_MAX;c.backs={1,1,0};c.partial=true;c.homes=false;
    x=one(c,8,false,false);
    ck(!x.ok&&!x.refused&&x.err=="KV partial lend arithmetic exceeds the byte domain");
    ck(std::none_of(x.events.begin(),x.events.end(),[](const auto& s){return s.starts_with("lend:")||s=="lend_all";}));
    ck(std::find(x.events.begin(),x.events.end(),"restore")!=x.events.end());
    c=Config{};c.tp=true;auto old=calls();parity(c,8);ck(calls()==old);
    // Independent caller threads exercise registration after process first-use, same
    // native owner parity on each caller; policy counter is atomic.
    std::atomic<int> matched{0};
    std::vector<std::thread> workers;
    for(int i=0;i<8;++i)workers.emplace_back([&,i]{
        Config t;t.homes=i%2;t.backs={1,1,0};t.copies=16;
        if(one(t,12,false,false)==one(t,12,false,true))++matched;
    });
    for(auto& t:workers)t.join();
    ck(matched==8);
    if(real){
        HMODULE h=GetModuleHandleW(L"blood_m193.dll");ck(h!=nullptr);
        using Fn=uint64_t(*)(const uint8_t*,size_t,uint8_t*,size_t,uint8_t*,size_t);
        auto fn=reinterpret_cast<Fn>(GetProcAddress(h,"mf_mistral_kv_owner_v1"));
        auto enter=reinterpret_cast<int32_t(*)()>(GetProcAddress(h,"blood_thread_enter"));
        auto leave=reinterpret_cast<void(*)()>(GetProcAddress(h,"blood_thread_leave"));
        auto version=reinterpret_cast<uint32_t(*)()>(GetProcAddress(h,"mf_mistral_kv_owner_v1_abi"));
        ck(fn&&enter&&leave&&version&&version()==1&&enter()==0);
        Input in{1,uint64_t(Phase::Reserve),0,1,0,0,10,100,20,30,0,0};
        Output expected{},actual{};std::array<uint8_t,32> err{};
        ck(stock(in,expected));
        auto call=[&](size_t ni,size_t no){return fn(reinterpret_cast<const uint8_t*>(in.data()),ni,
            reinterpret_cast<uint8_t*>(actual.data()),no,err.data(),err.size());};
        ck(call(sizeof(in),sizeof(actual))==0&&actual==expected);
        Output sentinel{};sentinel.fill(0xa5a5a5a5a5a5a5a5ull);
        auto invalid=[&](size_t ni,size_t no){actual=sentinel;ck(call(ni,no)!=0&&actual==sentinel);};
        invalid(sizeof(in)-1,sizeof(actual));invalid(sizeof(in),sizeof(actual)-1);
        invalid(sizeof(in)+8,sizeof(actual));invalid(sizeof(in),sizeof(actual)+8);
        in[0]=2;invalid(sizeof(in),sizeof(actual));in[0]=1;
        in[1]=11;invalid(sizeof(in),sizeof(actual));in[1]=uint64_t(Phase::Reserve);
        in[Attempt]=4;invalid(sizeof(in),sizeof(actual));in[Attempt]=0;
        in[Keep]=2;invalid(sizeof(in),sizeof(actual));in[Keep]=1;
        in[Shrunk]=1;invalid(sizeof(in),sizeof(actual));in[Shrunk]=0;
        in[A]=UINT64_MAX;invalid(sizeof(in),sizeof(actual));
        in={1,uint64_t(Phase::LendSize),1,1,0,1,UINT64_MAX,9,0,0,0,0};
        invalid(sizeof(in),sizeof(actual));leave();
    }
    // Runtime OFF in an ON binary: legal owner cases still match and no accepted call increments.
    auto n=calls();_putenv_s("BLOOD_MF_MISTRAL_KV_OWNER","0");parity(Config{},12);ck(calls()==n);
    _putenv_s("BLOOD_MF_MISTRAL_KV_OWNER","");parity(Config{},12);ck(calls()==n);
    ck(real?n>0:n==0);
    std::printf("Mistral5 actual extracted ensure/trim owner PASS %d checks, accepted=%llu\n",checks,(unsigned long long)n);
}
