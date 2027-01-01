#include "models/qwen4exp/serve/slot_zero_backing.hpp"
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
using namespace basalt::models::qwen4exp::serve;
using basalt::model::Result;
using basalt::model::Status;
static int checks=0;
static void ck(bool ok){++checks;if(!ok){std::printf("FAIL %d\n",checks);std::abort();}}
struct Case {
    std::vector<SlotZeroSide> sides;
    std::vector<std::string> events;
    Result backing{};
    bool map=true;
    int fail_clear=-1;
    bool lent=false;
    bool prompt_read=true;
    Result finish_result{};
    Result run(int64_t keep) {
        return zero_backed_sides((int)sides.size(),keep,
            [&](int k){return sides.at((size_t)k);},
            [&](int64_t first){ck(first==1);
                const auto do_back=[&](int64_t n,const char* event){ck(n==1);events.push_back(event);
                    if(!backing.ok())return backing;
                    if(map)for(auto& s:sides)if(s.fixed_cells==0){s.fixed_cells=8192;s.mapped=1;}
                    return Result{};};
                return back_zero_state(lent,prompt_read,first,
                    [&]{events.push_back("finish-loan");return finish_result;},
                    [&](int64_t n){return do_back(n,"read-back1");},
                    [&](int64_t n){return do_back(n,"back1");});},
            [&](int k,bool empty){const auto s=sides.at((size_t)k);ck(empty==(s.fixed_cells==0));
                ck(empty?s.mapped==0:(s.fixed_cells==-1||s.fixed_cells>0));
                events.push_back((empty?"skip":"clear")+std::to_string(k));
                return k==fail_clear?Result{Status::Error,"clear failed"}:Result{};});
    }
};
int main(){
    {Case c{{{0,0}}};ck(c.run(1).ok());ck(c.events==std::vector<std::string>{"back1","clear0"});}
    {Case c{{{0,0}}};ck(c.run(5023).ok());ck(c.events==std::vector<std::string>{"back1","clear0"});}
    {Case c{{{0,0},{-1,0}}};ck(c.run(1).ok());ck(c.events==std::vector<std::string>{"back1","clear0","clear1"});}
    {Case c{{{8192,100},{1024,100}}};ck(c.run(9000).ok());ck(c.events==std::vector<std::string>{"clear0","clear1"});}
    {Case c{{{-1,0}}};ck(c.run(1).ok());ck(c.events==std::vector<std::string>{"clear0"});}
    for(int64_t keep:{-1,0}){
        {Case c{{{0,0},{-1,0}}};ck(c.run(keep).ok());ck(c.events==std::vector<std::string>{"skip0","clear1"});}
        {Case c{{{0,15},{0,0}}};ck(c.run(keep).ok());ck(c.events==std::vector<std::string>{"back1","clear0","clear1"});}
        {Case c{{{8192,9},{0,0}}};ck(c.run(keep).ok());ck(c.events==std::vector<std::string>{"clear0","skip1"});}
    }
    for(auto st:{Status::Refused,Status::Error}){
        Case c{{{8192,8},{0,0}}};c.backing={st,"back failed",true};auto r=c.run(1);
        ck(r.status==st&&r.message=="back failed"&&r.host_pressure);ck(c.events==std::vector<std::string>{"back1"});
        ck(c.sides[0].fixed_cells==8192&&c.sides[1].fixed_cells==0);
    }
    {Case c{{{8192,8},{0,0}}};c.map=false;ck(c.run(1).status==Status::Error);ck(c.events==std::vector<std::string>{"back1"});}
    {Case c{{{8192,8},{-2,0}}};ck(c.run(1).status==Status::Error);ck(c.events.empty());}
    {Case c{{{0,0},{0,0}}};c.fail_clear=0;ck(c.run(1).status==Status::Error);ck(c.events==std::vector<std::string>{"back1","clear0"});}
    // COW/drop-shared has its own existing owner sequencing before this
    // helper. A retained private mapped prefix is not backed a second time;
    // a discarded wholly empty side needs first backing before device zero.
    {Case c{{{8192,12}}};c.events.push_back("cow-restored");ck(c.run(4).ok());ck(c.events==std::vector<std::string>{"cow-restored","clear0"});}
    {Case c{{{0,0}}};c.events.push_back("cow-unmapped");ck(c.run(4).ok());ck(c.events==std::vector<std::string>{"cow-unmapped","back1","clear0"});}
    {Case c{{{0,0}}};c.lent=true;ck(c.run(1).ok());ck(c.events==std::vector<std::string>{"finish-loan","read-back1","clear0"});}
    {Case c{{{0,0}}};c.lent=true;ck(c.run(-1).ok());ck(c.events==std::vector<std::string>{"skip0"});}
    {Case c{{{0,0}}};c.lent=true;c.finish_result={Status::Error,"return failed"};auto r=c.run(1);ck(r.status==Status::Error&&r.message=="return failed");ck(c.events==std::vector<std::string>{"finish-loan"});}
    {Case c{{{8192,8},{0,0}}};c.lent=true;c.backing={Status::Refused,"no room"};auto r=c.run(1);ck(r.status==Status::Refused&&r.message=="no room");ck(c.events==std::vector<std::string>{"finish-loan","read-back1"});}
    {Case c{{{8192,8}}};c.lent=true;ck(c.run(4).ok());ck(c.events==std::vector<std::string>{"clear0"});}
    {Case c{{{0,0}}};c.lent=true;c.events.push_back("cow-unmapped");ck(c.run(4).ok());ck(c.events==std::vector<std::string>{"cow-unmapped","finish-loan","read-back1","clear0"});}
    {Case c{{{0,0}}};c.lent=true;c.prompt_read=false;c.backing={Status::Error,"another prompt owns loan"};auto r=c.run(1);ck(r.status==Status::Error&&r.message=="another prompt owns loan");ck(c.events==std::vector<std::string>{"back1"});}
    {Case c{{{8192,8}}};c.lent=true;c.prompt_read=false;ck(c.run(4).ok());ck(c.events==std::vector<std::string>{"clear0"});}
    // Exhaustive small side-state combinations and positive/default/pure clear.
    for(const SlotZeroSide a:std::vector<SlotZeroSide>{{-1,0},{0,0},{0,64},{8192,64}})
    for(const SlotZeroSide b:std::vector<SlotZeroSide>{{-1,0},{0,0},{0,64},{8192,64}})
    for(int64_t keep:{-1,0,1,8192}){
        Case c{{a,b}};const bool need=(a.fixed_cells==0&&(keep>0||a.mapped>0))||(b.fixed_cells==0&&(keep>0||b.mapped>0));
        ck(c.run(keep).ok());ck(c.events.size()==size_t(2+need));if(need)ck(c.events.front()=="back1");
    }
    std::printf("B3 lazy zero owner order PASS %d checks\n",checks);
}
