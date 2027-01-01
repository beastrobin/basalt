// Exact original and corrected direct_dispatch/fetch_direct_ssd/finish_dispatch bodies.
// Only CUDA/IO and oldest_slot selection are controlled CPU transport; no hardware claim.
#include "basalt/core/m315_blood_direct_load.hpp"
#include <windows.h>
#include <array>
#include <vector>
#include <tuple>
#include <string>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#include <atomic>
namespace m315=basalt::core::m315;
namespace platform {struct DirectFile{static uint64_t alignment(){return 4096;}};}
static constexpr int cudaSuccess=0;
static std::vector<int>* waits=nullptr;
static int wait_fail=-1;
int cudaEventSynchronize(int ev){waits->push_back(ev);return int(waits->size())==wait_fail?1:0;}
static uint8_t mem[16*8192+512*8192]{};
static uint8_t devmem[16*8192+512*8192]{};
static uint8_t slots_mem[64*8192]{};
struct Common{
    static constexpr int kMaxK=512,kStageSlots=16;
    struct Use{int nt=0;};
    struct Lookup{
        int k=0,experts[kMaxK]{};
        const uint8_t *dev[kMaxK]{},*host[kMaxK]{},*peer[kMaxK]{};
        bool again[kMaxK]{},fetched[kMaxK]{},reading[kMaxK]{},dropped[kMaxK]{};
    };
    struct State{};
    struct Blob{uint64_t off=0,bytes=0;void* dst=nullptr;State* state=nullptr;};
    struct Reads{bool open=true;int starts=0;bool is_open()const{return open;}void start(const std::vector<Blob>&){++starts;}}reads_;
    struct DirectPending{int layer,expert,vram_slot,stage_slot;uint64_t bytes;bool operator==(const DirectPending&)const=default;};
    struct DispatchChange{int base,expert,old,slot;bool operator==(const DispatchChange&)const=default;};
    struct Settings{struct Range{uint64_t offset=65536,bytes=16*1024*1024;}range;
        int admit_margin=2,prompt_admit_margin=1,admit_uses=1;}s_;
    struct Cache{bool shared_=false;bool shared()const{return shared_;}uint8_t* device_slot(int32_t s){return slots_mem+size_t(s)*8192;}}cache_;
    int n_expert_=512,stage_head_=0,token_=1;
    uint64_t tick_=10,stage_stride_=8192;
    bool tier_failed_=false,overflow_used_=false,byuse=true,no_slot=false;
    int64_t cpu_=1000,fetched_=0,overflow_reads_=0,read_=0;
    std::vector<int> stage_trace;
    int fail_overflow=-1,overflow_waits=0,drains=0;
    uint8_t *stage_buf_=mem,*stage_dev_=devmem,*overflow_host_=mem+16*8192,*overflow_dev_=devmem+16*8192;
    int stage_ev_[16]{};bool stage_in_flight_[16]{};
    std::vector<int32_t> owner_,logical_owner_,logical_res_,res_,phys_;
    std::vector<uint16_t> looks_;
    std::vector<uint64_t> stamp_,offsets_,sizes_;
    std::vector<uint8_t> busy_,prompt_hits_;
    std::vector<uint64_t> prompt_until_;
    std::vector<uint32_t> slot_prefix_;
    State read_states_[kMaxK]{};int read_index_[kMaxK]{};
    std::vector<DirectPending> direct_pending_;
    std::vector<DispatchChange> dispatch_changes_;
    std::vector<Blob> blobs_;
    std::vector<int> mapped_reads_;
    Common(){
        owner_.assign(24,-1);res_.assign(n_expert_,-1);looks_.resize(n_expert_);stamp_.assign(n_expert_,0);busy_.assign(24,0);
        offsets_.resize(n_expert_);sizes_.resize(n_expert_);slot_prefix_.assign(24,0);
        prompt_hits_.assign(n_expert_,0);prompt_until_.assign(1,5);
        for(int i=0;i<n_expert_;++i){offsets_[i]=s_.range.offset+4096*i+((i%4)*256);sizes_[i]=512+(i%3)*256;looks_[i]=i%7;}
        for(int i=0;i<16;++i){stage_ev_[i]=i;stage_in_flight_[i]=true;}
    }
    int base_slots()const{return 20;}
    bool vram_by_use()const{return byuse;}
    uint64_t blob_off_at(int,int e)const{return offsets_.at(size_t(e));}
    uint64_t blob_bytes_at(int,int e)const{return sizes_.at(size_t(e));}
    const uint8_t* slot_ptr(int s)const{return slots_mem+size_t(s)*8192;}
    int32_t oldest_slot(int,bool,uint64_t& best,uint64_t,uint64_t,const int32_t* logical=nullptr,const uint8_t* hits=nullptr){
        best=~0ull;if(no_slot)return -1;
        int winner=-1;
        for(int i=0;i<int(owner_.size());++i){
            if(busy_[i])continue;const int e=logical?logical[i]:owner_[i];
            if(e>=0&&byuse&&stamp_[e]==tick_)continue;
            if(winner<0){winner=i;}
            else {
                const int w=logical?logical[winner]:owner_[winner];
                if(e<0&&w>=0)winner=i;
                else if(e>=0&&w>=0&&(looks_[e]<looks_[w]||(looks_[e]==looks_[w]&&hits&&hits[w]&&!hits[e])))winner=i;
            }
        }
        if(winner>=0){int e=logical?logical[winner]:owner_[winner];best=e<0?0:stamp_[e];}
        else if(byuse)best=tick_;
        return winner;
    }
    bool wait_overflow(){++overflow_waits;return overflow_waits!=fail_overflow;}
    // Controlled drain matches both owners' calls; actual logical rollback is extracted below.
    void drain_direct_pending(){++drains;direct_pending_.clear();}
    void finish_dispatch(bool);
};
struct Stock:Common{void direct_dispatch(int,const Lookup&,const Use*,const int*,bool*);int fetch_direct_ssd(int,Lookup&,const Use*,const int*);};
struct Candidate:Common{void direct_dispatch(int,const Lookup&,const Use*,const int*,bool*);int fetch_direct_ssd(int,Lookup&,const Use*,const int*);};
#include "m315_actual.inc"
static int checks=0;
void ck(bool ok){++checks;if(!ok){printf("FAIL %d status=%d calls=%llu\n",checks,int(m315::last_status()),(unsigned long long)m315::m315_calls());fflush(stdout);std::abort();}}
void gate(bool b){_putenv_s("BLOOD_M315_DIRECT_LOAD",b?"1":"0");}
void compare(const Common& a,const Common& b,const Common::Lookup& x,const Common::Lookup& y){
    ck(a.stage_head_==b.stage_head_&&a.tier_failed_==b.tier_failed_&&a.overflow_used_==b.overflow_used_&&
       a.cpu_==b.cpu_&&a.fetched_==b.fetched_&&a.overflow_reads_==b.overflow_reads_&&a.read_==b.read_&&
       a.drains==b.drains&&a.overflow_waits==b.overflow_waits&&a.reads_.starts==b.reads_.starts);
    ck(a.owner_==b.owner_&&a.busy_==b.busy_&&a.stamp_==b.stamp_&&a.res_==b.res_&&a.logical_owner_==b.logical_owner_&&
       a.logical_res_==b.logical_res_&&a.slot_prefix_==b.slot_prefix_&&a.direct_pending_==b.direct_pending_&&
       a.dispatch_changes_==b.dispatch_changes_&&a.mapped_reads_==b.mapped_reads_&&a.stage_trace==b.stage_trace);
    ck(a.blobs_.size()==b.blobs_.size());
    for(size_t i=0;i<a.blobs_.size();++i){const auto& l=a.blobs_[i];const auto& r=b.blobs_[i];
        ck(l.off==r.off&&l.bytes==r.bytes&&l.dst==r.dst&& (l.state==nullptr)==(r.state==nullptr));
        if(l.state)ck(l.state-a.read_states_==r.state-b.read_states_);
    }
    for(int i=0;i<16;++i)ck(a.stage_in_flight_[i]==b.stage_in_flight_[i]);
    for(int i=0;i<x.k;++i)ck(x.dev[i]==y.dev[i]&&x.host[i]==y.host[i]&&x.fetched[i]==y.fetched[i]&&x.reading[i]==y.reading[i]&&a.read_index_[i]==b.read_index_[i]);
}
void scenario(int n,bool retained,bool use_rows,bool start_rows,bool no_slot,bool shared,int fail_wait,int fail_overflow,bool mutate_dev,int seed){
    Stock a;Candidate b;Common::Lookup x,y;
    auto init=[&](Common& c){
        c.no_slot=no_slot;c.cache_.shared_=shared;c.fail_overflow=fail_overflow;c.stage_head_=seed%16;
        if(retained){c.logical_res_.assign(c.n_expert_,-1);c.logical_owner_=c.owner_;
            for(int i=0;i<std::min(n,12);++i){c.logical_res_[i]=i;c.logical_owner_[i]=i;}}
        if(seed%2){for(int i=0;i<12;++i){c.owner_[i]=300+i;c.res_[300+i]=i;c.prompt_hits_[300+i]=i%2;}}
        if(seed%3==0)c.s_.admit_uses=0;
        if(seed%4==0)c.byuse=false;
    };init(a);init(b);
    std::mt19937 rng(seed);
    std::array<Common::Use,512> uses{};std::array<int,513> start{};
    x.k=n;
    for(int i=0;i<n;++i){
        x.experts[i]=i%4==3&&seed%2?i-1:i;
        x.again[i]=i%3!=1;x.dropped[i]=i%13==5;x.peer[i]=i%19==7?devmem:nullptr;
        x.host[i]=mem;
        if(mutate_dev&&i%11==6)x.dev[i]=slots_mem+8192*(i%20);
        uses[i].nt=int(rng()%17+1);start[i+1]=start[i]+uses[i].nt;
    }
    y=x;
    wait_fail=fail_wait;gate(false);waits=&a.stage_trace;
    auto ar=a.fetch_direct_ssd(0,x,use_rows?uses.data():nullptr,start_rows?start.data():nullptr);
    gate(true);waits=&b.stage_trace;
    auto br=b.fetch_direct_ssd(0,y,use_rows?uses.data():nullptr,start_rows?start.data():nullptr);
    ck(ar==br);compare(a,b,x,y);
}
void concrete_order(bool real){
    int order[4]={2,3,1,0};int rows[4]={1,2,4,3};bool gpu[4]={false,true,false,true};
    gate(true);
    const bool ok=m315::order_consumed(order,4,4,true,true,[&](int i){return rows[i];},[&](int i){return gpu[i];});
    if(real)ck(ok);
    if(ok)ck(std::vector<int>(order,order+4)==std::vector<int>{3,1,2,0});
}
void raw(){
    auto h=GetModuleHandleW(L"blood_m193.dll");ck(h!=nullptr);
    using Fn=uint64_t(*)(uint8_t*,size_t,uint8_t*,size_t,uint8_t*,size_t);
    auto f=reinterpret_cast<Fn>(GetProcAddress(h,"m315_direct_order_v2"));
    auto g=reinterpret_cast<Fn>(GetProcAddress(h,"m315_direct_stage_v2"));
    auto abi=reinterpret_cast<uint32_t(*)()>(GetProcAddress(h,"m315_direct_load_v2_abi"));
    auto enter=reinterpret_cast<int32_t(*)()>(GetProcAddress(h,"blood_thread_enter"));
    auto leave=reinterpret_cast<void(*)()>(GetProcAddress(h,"blood_thread_leave"));
    ck(f&&g&&abi&&enter&&leave&&enter()==0&&abi()==2&&!GetProcAddress(h,"m315_direct_load_schedule"));
    m315::OrderInput x{};x[0]=2;x[1]=512;x[2]=512;x[3]=1;x[4]=1;
    for(size_t i=0;i<512;++i){x[6+i*3]=511-i;x[7+i*3]=i%31;x[8+i*3]=i%2;}
    m315::OrderOutput y{},expected{};std::array<uint8_t,64> err{};
    auto call=[&](size_t ni,size_t no){return f(reinterpret_cast<uint8_t*>(x.data()),ni,reinterpret_cast<uint8_t*>(y.data()),no,err.data(),err.size());};
    ck(m315::order_stock(x,expected)&&call(sizeof(x),sizeof(y))==0&&y==expected);
    ck(call(8,sizeof(y))!=0);ck(call(sizeof(x)-1,sizeof(y))!=0);ck(call(sizeof(x),sizeof(y)-1)!=0);
    auto old=x;for(auto [i,v]:std::vector<std::pair<size_t,uint64_t>>{{0,1},{1,513},{2,513},{3,2},{4,2},{5,1},{6,512},{9,511},{7,UINT64_MAX},{8,2}}){
        x=old;x[i]=v;ck(call(sizeof(x),sizeof(y))!=0);}
    m315::StageInput s={2,15,16,4096,65536+768,1000,65536,1768,8192,0,1,1,2,8,1,1,1,0};
    m315::StageOutput o{},e{};
    auto stage=[&](size_t ni,size_t no){return g(reinterpret_cast<uint8_t*>(s.data()),ni,reinterpret_cast<uint8_t*>(o.data()),no,err.data(),err.size());};
    ck(m315::stage_stock(s,e)&&stage(sizeof(s),sizeof(o))==0&&o==e&&o[4]==0&&o[8]==0);
    ck(stage(8,sizeof(o))!=0);ck(stage(sizeof(s)-1,sizeof(o))!=0);ck(stage(sizeof(s),sizeof(o)-1)!=0);
    auto saved=s;for(auto [i,v]:std::vector<std::pair<size_t,uint64_t>>{{0,1},{1,16},{2,0},{3,0},{4,1},{5,UINT64_MAX},{7,1},{7,UINT64_MAX},{8,1},{9,2},{10,2},{11,2},{12,UINT64_MAX},{13,65536},{14,65536},{15,2},{16,2},{17,1}}){
        s=saved;s[i]=v;ck(stage(sizeof(s),sizeof(o))!=0);}
    leave();
}
void failure_cases(){
    gate(true);
    // First regular stage wait fails after cursor advance but before actual read/owner mutation.
    Candidate b;Common::Lookup l;l.k=1;l.experts[0]=0;l.again[0]=true;
    const auto before=m315::m315_calls();wait_fail=1;waits=&b.stage_trace;
    ck(b.fetch_direct_ssd(0,l,nullptr,nullptr)==1&&b.tier_failed_&&b.stage_head_==1&&b.stage_trace.size()==1);
    ck(b.blobs_.empty()&&b.reads_.starts==0&&b.owner_[0]==-1&&m315::m315_calls()==before);
    // Invalid actual extent must not wait, queue, publish residency or count any plan.
    Candidate bad;bad.sizes_[0]=UINT64_MAX;Common::Lookup x;x.k=1;x.experts[0]=0;x.again[0]=true;
    wait_fail=-1;waits=&bad.stage_trace;
    ck(bad.fetch_direct_ssd(0,x,nullptr,nullptr)==1&&bad.tier_failed_&&bad.stage_head_==0&&bad.stage_trace.empty());
    ck(bad.blobs_.empty()&&bad.reads_.starts==0&&bad.owner_[0]==-1&&m315::m315_calls()==before);
}
void fault_axes(const std::string& mode){
    const bool order=mode.rfind("order",0)==0,stage=mode.rfind("stage",0)==0;
    m315::OrderInput in{};in[0]=2;in[1]=2;in[2]=2;in[3]=1;in[4]=1;in[6]=0;in[7]=3;in[8]=0;in[9]=1;in[10]=2;in[11]=1;
    m315::OrderOutput o{};m315::StageInput si={2,1,16,4096,65536,1024,65536,65536,8192,0,1,1,2,8,1,1,1,0};m315::StageOutput so{};
    auto n=m315::m315_calls();
    const bool native_lifecycle=mode=="enter_native"||mode=="leave_native"||mode=="late_trap"||mode=="late_cdtrap";
    ck(m315::resolve_order(in,o)==stage);
    if(!stage)ck(o==m315::OrderOutput{});
    if(native_lifecycle)ck(m315::last_status()==m315::Status::Trap);
    ck(m315::resolve_stage(si,so)==order);
    if(!order)ck(so==m315::StageOutput{});
    if(native_lifecycle)ck(m315::last_status()==m315::Status::Trap);
    ck(m315::m315_calls()==n); // validated direct plans alone are not consumed
    if(!order&&!stage)ck(n==0);else ck(n>0);
    if(native_lifecycle){
        auto h=GetModuleHandleW(L"blood_m193.dll");
        auto counts=reinterpret_cast<uint64_t(*)(uint32_t)>(GetProcAddress(h,"m315_test_lifecycle"));
        ck(counts!=nullptr);
        const auto e=counts(0),l=counts(1),b=counts(2);
        ck(e==l&&l==b);
        ck(mode=="enter_native"?e==0:e>0);
    }
}
int main(int argc,char**argv){
    const std::string mode=argc>1?argv[1]:"real";gate(true);
    for(int i=0;i<24;++i)scenario(i%4==0?512:i%4==1?41:i%4==2?8:0,
        i%2!=0,i%3==0,i%3==1,i%7==0,i%5==0,i%6==0?2:-1,i%9==0?1:-1,i%4!=0,i+1);
    concrete_order(mode=="real");failure_cases();
    if(mode=="real"){ck(m315::m315_calls()>0);raw();}
    else fault_axes(mode);
    printf("M315 v2 original stock vs actual extracted owner %s PASS %d checks calls=%llu\n",mode.c_str(),checks,(unsigned long long)m315::m315_calls());
}
