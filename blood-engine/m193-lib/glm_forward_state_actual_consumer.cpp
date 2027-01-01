#include "basalt/core/glm_forward_state.hpp"
#include "basalt/core/checkpoint_regions.hpp"
#include <array>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>
#include <cstdlib>
#include <stdexcept>
using namespace basalt;
using namespace basalt::core;
using namespace std;
constexpr int kExpertRows=8,cudaMemcpyDeviceToDevice=0,cudaSuccess=0;
int fail_copy=-1;
vector<size_t> trace;
int cudaMemcpyAsync(void* d,const void* s,size_t n,int,int){
    int k=int(trace.size());trace.push_back(n);
    if(k==fail_copy)return 1;
    memcpy(d,s,n);return 0;
}
bool ck(int rc,const char* what,string& err){if(rc){err=what;return false;}return true;}
struct Geometry{int n_head=2,kda_head_dim=3,n_embd=8,conv=2;int n_model_layers()const{return 3;}
    bool is_mla(int l)const{return l==1;}};
size_t kda_first_floats(const Geometry& g){return size_t(g.n_head)*g.kda_head_dim*(g.kda_head_dim+3*(g.conv-1));}
struct Caches{
    array<array<float,18>,2> state{},conv{};float* kda_state(int,int l){return state[l].data();}
    float* kda_conv(int,int l){return conv[l].data();}
    uint64_t context()const{return 256;}
};
struct Session{Caches c;Caches& caches(){return c;}int stream(){return 0;}};
struct GlmForward{
    Geometry geo_;Session session_;
    array<float,72> first{};
    float* kda_first_=nullptr;
    int64_t kda_end_=-1,kda_first_pos_=-1;
    bool drafts_=true;int mtp_keep_=2;int64_t mtp_prev_pos_=5;
    int mtp_prev_n_sel_[2]={2,4},mtp_sel_stride_=4;
    float h[16]{};int32_t ids[8]{};
    float* mtp_prev_h_=h;int32_t* mtp_prev_ids_=ids;
    GlmForward(){for(size_t i=0;i<first.size();++i)first[i]=float(i+1);}
    int mtp_keep_row(int64_t p) const {
        if (p < 0 || mtp_keep_ == 0 || p > mtp_prev_pos_) return -1;
        const int64_t back = mtp_prev_pos_ - p;
        return back < mtp_keep_ ? mtp_keep_ - 1 - (int) back : -1;
    }
    bool first_row_back(string&);
    bool settle_at(int64_t,string&);bool settle_at_stock(int64_t,string&);
    bool begin_recurrent_window(int64_t,int,string&);bool begin_recurrent_window_stock(int64_t,int,string&);
    bool running_state(int64_t,bool,RunningState&,string&);bool running_state_stock(int64_t,bool,RunningState&,string&);
    bool restored(int64_t,const uint8_t*,string&);bool restored_stock(int64_t,const uint8_t*,string&);
    void reset(int end,int firstpos,bool has){kda_end_=end;kda_first_pos_=firstpos;kda_first_=has?first.data():nullptr;}
    auto owner()const{return array<int64_t,6>{kda_end_,kda_first_pos_,mtp_keep_,mtp_prev_pos_,mtp_prev_n_sel_[0],mtp_prev_n_sel_[1]};}
    auto regs(const RunningState& s)const{
        vector<pair<size_t,size_t>> v;
        for(size_t i=0;i<s.regions.size();++i){
            const auto* base=i==0?(const uint8_t*)h:(const uint8_t*)ids;
            v.emplace_back(size_t((const uint8_t*)s.regions[i].dev-base),s.regions[i].bytes);
        }return v;
    }
};
#include "glm_forward_state_stock.inc"
#include "glm_forward_state_actual.inc"
int checks=0;uint64_t expected_calls=0;
void need(bool b,const char* what){++checks;if(!b)throw runtime_error(what);}
void parity(GlmForward& a,GlmForward& b,bool sa,bool sb,const string& ea,const string& eb,const vector<size_t>& prev){
    need(sa==sb&&ea==eb,"result/error mismatch");
    need(a.owner()==b.owner(),"owner transition mismatch");
    need(a.session_.c.state==b.session_.c.state&&a.session_.c.conv==b.session_.c.conv&&prev==trace,"partial copy mismatch");
}
int main(int argc,char**argv){
    namespace gs=basalt::core::glm_forward_state;
    bool real=argc>1&&string(argv[1])=="real";
    _putenv_s("BLOOD_GLM_FORWARD_STATE",argc>1&&string(argv[1])=="off"?"0":"1");
    try {
        for(int end:{-1,0,4,8})for(int fp:{-1,1,4})for(bool has:{false,true})
        for(int pos=0;pos<9;++pos)for(int failure:{-1,0,1,2,3}){
            GlmForward a,b;a.reset(end,fp,has);b.reset(end,fp,has);string ea,eb;
            fail_copy=failure;trace.clear();auto sa=a.settle_at_stock(pos,ea);auto prev=trace;
            trace.clear();++expected_calls;auto sb=b.settle_at(pos,eb);parity(a,b,sa,sb,ea,eb,prev);
            if(!sa&&has&&pos==fp&&pos>0&&pos!=end){
                fail_copy=-1;ea.clear();eb.clear();trace.clear();sa=a.settle_at_stock(pos,ea);prev=trace;
                trace.clear();++expected_calls;sb=b.settle_at(pos,eb);parity(a,b,sa,sb,ea,eb,prev);
            }
            for(int rows:{1,2,8,9}){
                GlmForward c,d;c.reset(end,fp,has);d.reset(end,fp,has);ea.clear();eb.clear();
                fail_copy=failure;trace.clear();sa=c.begin_recurrent_window_stock(pos,rows,ea);prev=trace;
                trace.clear();++expected_calls;sb=d.begin_recurrent_window(pos,rows,eb);parity(c,d,sa,sb,ea,eb,prev);
                if(!sa){
                    fail_copy=-1;ea.clear();eb.clear();trace.clear();sa=c.begin_recurrent_window_stock(pos,rows,ea);prev=trace;
                    trace.clear();++expected_calls;sb=d.begin_recurrent_window(pos,rows,eb);parity(c,d,sa,sb,ea,eb,prev);
                }
            }
        }
        for(bool drafts:{false,true})for(bool save:{false,true})for(int keep=0;keep<=2;++keep)
        for(int newest:{-1,0,1,5})for(int pos=0;pos<8;++pos){
            GlmForward a,b;a.drafts_=b.drafts_=drafts;a.mtp_keep_=b.mtp_keep_=keep;a.mtp_prev_pos_=b.mtp_prev_pos_=newest;
            RunningState x,y;x.head=y.head={17,19};string ea,eb;
            expected_calls+=drafts;auto sa=a.running_state_stock(pos,save,x,ea),sb=b.running_state(pos,save,y,eb);
            need(sa==sb&&ea==eb&&x.head==y.head&&a.regs(x)==b.regs(y)&&a.owner()==b.owner(),"checkpoint region/head mismatch");
        }
        for(bool drafts:{false,true})for(bool present:{false,true})for(int ver:{-1,0,1,2})
        for(int count:{-1,0,1,4,5})for(int pos:{0,1,7}){
            GlmForward a,b;a.drafts_=b.drafts_=drafts;int32_t h[2]={ver,count};string ea,eb;
            auto p=present?(uint8_t*)h:nullptr;
            ++expected_calls;auto sa=a.restored_stock(pos,p,ea),sb=b.restored(pos,p,eb);
            need(sa==sb&&ea==eb&&a.owner()==b.owner(),"restore mutation/validation mismatch");
        }
        GlmForward a;a.reset(7,4,true);auto was=a.owner();string e;trace.clear();
        need(!a.begin_recurrent_window(INT64_MAX,8,e)&&a.owner()==was&&trace.empty(),"overflow must refuse before copy");
        RunningState st;a.mtp_keep_=3;auto before=a.owner();
        need(!a.running_state(1,true,st,e)&&st.regions.empty()&&st.head.empty()&&a.owner()==before,"invalid keep no publication");
        a.mtp_keep_=2;a.mtp_prev_h_=nullptr;
        need(!a.running_state(6,true,st,e)&&st.regions.empty()&&st.head.empty(),"missing backing no publication");
        auto calls=gs::calls();
        need(real?calls==expected_calls:calls==0,"Blood acceptance counter mismatch");
        _putenv_s("BLOOD_GLM_FORWARD_STATE","0");a.mtp_prev_h_=a.h;a.mtp_keep_=2;
        need(a.running_state(6,true,st,e)&&gs::calls()==calls,"runtime off fallback");
        cout<<"Actual GLM KDA/MTP owner PASS "<<checks<<" checks accepted="<<calls<<"\n";return 0;
    }catch(const exception& e){cerr<<e.what()<<" at "<<checks<<"\n";return 1;}
}
