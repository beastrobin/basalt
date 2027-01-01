#include "models/qwen4exp/serve/slot_kv_lifecycle.hpp"
#include "models/qwen4exp/serve/pool_floor_room.hpp"
#include <windows.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <tuple>
#include <vector>
using namespace basalt::core::sol_slot_kv;
namespace life=basalt::models::qwen4exp::serve::slot_kv_lifecycle;
namespace q=basalt::models::qwen4exp::serve;
static int checks=0;
static void ck(bool ok){++checks;if(!ok){std::fprintf(stderr,"FAIL check %d status=%d\n",checks,(int)last_status());std::abort();}}
static void val(Plan p,int64_t v){ck(v>=0&&p.action==Action::Value&&p.value==uint64_t(v));}
static int64_t original_growth(bool has_pos,bool batch,int64_t pos,int64_t held,int64_t shared,int64_t pn,int64_t need,int64_t max,int64_t grow){
    if(!has_pos)return need;
    int64_t grown=0;
    if(!batch)return std::min(std::max(need,std::min(pos+grow,max)),max);
    if(shared>0){
        const auto priv=std::max<int64_t>(0,held-shared);
        grown=priv>0?std::min(held+std::max(priv,grow/4),pos+grow):0;
    }else grown=std::min(std::max(2*held,grow/4),pos+grow);
    return std::min(std::max(need,std::min(std::max(pn,grown),max)),max);
}
static void consumer_cases(){
    constexpr int64_t grow=4096,max=8192;
    for(int64_t pos:{0,1,63,64,65,256,4095,4096,8192})
      for(int64_t held:{-1,0,1,255,1024,4096,8192})
        for(int64_t shared:{0,1,256,4096,8192})
          for(bool batch:{false,true}){
            auto pn=q::cells_for_positions(pos,max,32);
            ck(position_need(pos,max,32)==pn);
            auto minimum=std::max<int64_t>(0,held)+17;
            auto target=std::min(std::max(pn,minimum),max);
            val(need(pn,minimum,max),target);
            val(growth(true,batch,pos,held,batch?shared:0,batch?pn:0,target,max,grow),
                original_growth(true,batch,pos,held,batch?shared:0,batch?pn:0,target,max,grow));
          }
    val(need(0,-1,max),0);
    val(growth(false,true,0,0,0,0,713,max,grow),713); // restore minimum with no request positions
    val(growth(true,true,INT64_MAX,1,0,max,max,max,grow),max); // checked mathematical clamp
    ck(position_need(INT64_MAX,max,32)==max);
    ck(position_need(1,-1,32)==-1);
    ck(growth(true,true,1,0,0,1,max+1,max,grow).action==Action::Invalid);
    ck(need(0,0,-1).action==Action::Invalid);
    for(int b:{0,1,2,4})for(int slot:{0,1,3})for(int64_t pos:{-1,0,1,64,4096}) {
        const auto n=q::cells_for_positions(pos,max,32);
        val(keep(b,slot,pos,2048,n,grow),q::trim_keep_cells(b,slot,pos,2048,n,grow));
    }
    ck(keep(0,0,INT64_MAX,0,0,grow).action==Action::Invalid);
    // Shared actual queue driver: trim with an outstanding loan, resume/reuse
    // cancels only own pending value; other idle/canceled positions release
    // after return, exactly once and cleared before owner callback.
    std::vector<int64_t> duev(4,-1);
    ck(life::defer_or_clear(duev,1,712,true));
    ck(life::defer_or_clear(duev,3,0,true));
    ck(life::defer_or_clear(duev,2,90,true));
    ck(duev==std::vector<int64_t>({-1,712,90,0}));
    std::vector<std::pair<int,int64_t>> released;
    auto apply=[&](int b,int64_t p){ck(duev[b]==-1);released.emplace_back(b,p);};
    life::apply_due(duev,true,apply);ck(released.empty());
    life::cancel_pending(duev,1); // backing/reuse while loan out, never trim stale own state
    ck(duev[1]==-1&&duev[2]==90);
    life::apply_due(duev,false,apply);
    ck((released==std::vector<std::pair<int,int64_t>>{{2,90},{3,0}}));
    life::apply_due(duev,false,apply);ck(released.size()==2);
    ck(!life::defer_or_clear(duev,2,32,false)&&duev[2]==-1);
    ck(life::defer_or_clear(duev,5,8,true)&&duev.size()==6&&duev[5]==8);
    life::cancel_pending(duev,5);life::apply_due(duev,false,apply);ck(released.size()==2);
    ck(!life::defer_or_clear(duev,-1,1,true)&&duev.size()==6);
    // Shared exact rollback loop: snapshot owns each side, newest attempted
    // side first, poisoned side forced to zero, nonelastic -1 sentinel passed
    // through; failure on poisoned release does not demote original refusal.
    struct State {int id;bool poison;int64_t mapped;};
    struct Side {State* state;int64_t cells;};
    State s0{0,false,900},s1{1,true,800},s3{3,false,1024},s4{4,false,999};
    std::vector<Side> sides{{&s0,64},{&s1,25},{nullptr,-1},{&s3,-1},{&s4,0}};
    std::vector<std::tuple<int,int64_t,bool>> trace;
    auto poisoned=[](const State& s){return s.poison;};
    auto release=[&](int j,State& s,int64_t n,std::string& err,bool force){
        ck(j==s.id);
        trace.emplace_back(j,n,force);
        s.mapped=n;
        if(s.poison){err="poisoned";return false;}
        return true;
    };
    std::string why="pool short";
    ck(life::rollback_sides(sides,1,why,true,poisoned,release));
    ck((trace==std::vector<std::tuple<int,int64_t,bool>>{{4,0,true},{3,-1,false},{1,0,true},{0,64,false}}));
    ck(s0.mapped==64&&s1.mapped==0&&s3.mapped==-1&&s4.mapped==0&&why=="pool short");
    trace.clear();
    auto fail_release=[&](int j,State& s,int64_t n,std::string& err,bool force){
        bool ok=release(j,s,n,err,force);if(j==3){err="restore failure";return false;}return ok;
    };
    ck(!life::rollback_sides(sides,0,why,true,poisoned,fail_release));
    ck(why.find("slot rollback failed: restore failure")!=std::string::npos);
    ck((trace==std::vector<std::tuple<int,int64_t,bool>>{{4,0,false},{3,-1,false},{1,0,true},{0,64,false}}));
}
static void raw_tests(){
    HMODULE h=GetModuleHandleW(L"blood_m193.dll");
    using Fn=uint64_t(*)(uint8_t*,size_t,uint8_t*,size_t,uint8_t*,size_t);
    auto f=reinterpret_cast<Fn>(GetProcAddress(h,"sol_qwen_slot_kv_plan_v1"));
    auto enter=reinterpret_cast<int32_t(*)()>(GetProcAddress(h,"blood_thread_enter"));
    auto leave=reinterpret_cast<void(*)()>(GetProcAddress(h,"blood_thread_leave"));
    ck(h&&f&&enter&&leave&&enter()==0);
    Snapshot in{};std::array<uint64_t,4> out{};std::array<uint8_t,64> err{};
    auto raw=[&](size_t ni=sizeof(in),size_t no=sizeof(out)){
        out={};return f(reinterpret_cast<uint8_t*>(in.data()),ni,reinterpret_cast<uint8_t*>(out.data()),no,err.data(),err.size());
    };
    ck(raw(79,32)!=0);ck(raw(80,31)!=0);ck(raw(81,32)!=0);ck(raw(80,33)!=0);
    for(auto s:std::vector<Snapshot>{{0,64,1,128},{1,1,1,64,0,0,128,128,4096,4096},{2,0,0,0,1},{3,1,1},{4,0,1},{5,0,1,1,64,0,0,4096}}){
        in=s;auto p=stock(in);ck(raw()==0&&out[0]==0&&out[1]==uint64_t(p.action)&&out[2]==p.value&&out[3]==marker);
    }
    for(auto s:std::vector<Snapshot>{{6},{0,upper+1},{0,1,1,1,1},{1,1,1,64,0,0,5,6,5,4096},{1,0,0,1,0,0,0,0,9,4096},{2,0,7,0,1},{3,2,0},{4,0,1,1},{5,0,1,1,upper,0,0,1}}){
        in=s;ck(raw()!=0&&out[3]==0);
    }
    leave();
}
int main(int argc,char**argv){
    std::string mode=argc>1?argv[1]:"none";
    _putenv_s("BLOOD_SOL_QWEN_SLOT_KV",mode=="disabled"?"0":"1");
    if(mode=="none"){
        std::atomic<int> bad{0};std::vector<std::thread> th;
        for(int i=0;i<8;++i)th.emplace_back([&]{for(int j=0;j<64;++j){Plan p;Snapshot s{1,1,1,64,0,0,128,128,4096,4096};if(!resolve(s,p)||p.value!=1024||last_status()!=Status::Ok)++bad;}});
        for(auto& t:th)t.join();ck(bad==0&&calls()==512);
    }
    consumer_cases();
    Plan p;
    Snapshot snap{0,64,128,256};
    if(mode=="none"){ck(resolve(snap,p)&&last_status()==Status::Ok&&p.value==128&&calls()>512);raw_tests();}
    else if(mode=="disabled"||mode=="compile-disabled"){
        ck(calls()==0&&!blood_enabled()&&!GetModuleHandleW(L"blood_m193.dll"));
    }else {
        ck(!resolve(snap,p));
        const auto want=mode=="missing"?Status::DllFail:mode=="thread"?Status::ThreadFail:mode=="trap"||mode=="native"?Status::Trap:mode=="rc"?Status::BloodErr:Status::BadPlan;
        ck(last_status()==want&&calls()==0);
    }
    std::printf("SOL_SLOT_KV %s PASS %d consumer/raw checks accepted=%llu\n",mode.c_str(),checks,(unsigned long long)calls());
}
