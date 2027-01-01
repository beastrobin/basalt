#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>
#include <limits>
namespace basalt::core::glm_ring {
using Words=std::vector<uint64_t>;
constexpr uint64_t missing=UINT64_MAX, marker=73101, max_ne=4096, max_t=8192, max_k=8;
// Packed input: [ver,NE,T,K,cap,zero_copy,share,ring_cap], then starts[NE+1],
// positions[NE] (missing means no staging), present[NE], grouped pair IDs[starts[NE]].
// Output: [ver,marker,main_rows,peers,active,launches,bounds,n_slot,total_rows],
// map[P], tok[P], peer[NE], active[NE], bounds[2*(NE+1)], launches[6*NE].
// launch = {first place/pointer index, count, first row, rows, max rows, bounds offset}.
struct Layout {
    uint64_t ne,t,k,cap,z,share,ring_cap,p,starts,pos,present,pairs,map,tok,peer,active,bounds,launch,end;
};
inline bool layout(const Words& x,Layout& a){
    if(x.size()<8||x[0]!=1)return false;
    a.ne=x[1];a.t=x[2];a.k=x[3];a.cap=x[4];a.z=x[5];a.share=x[6];a.ring_cap=x[7];
    if(!a.ne||a.ne>max_ne||!a.t||a.t>max_t||!a.k||a.k>max_k||a.k>a.ne||a.cap<a.t||a.cap>max_t||a.z>1||a.share>1||a.ring_cap>a.ne)return false;
    a.p=a.t*a.k;a.starts=8;a.pos=a.starts+a.ne+1;a.present=a.pos+a.ne;a.pairs=a.present+a.ne;
    if(x.size()<a.pairs||x[a.starts]!=0||x[a.starts+a.ne]>a.p||x.size()!=a.pairs+x[a.starts+a.ne])return false;
    a.map=9;a.tok=a.map+a.p;a.peer=a.tok+a.p;a.active=a.peer+a.ne;a.bounds=a.active+a.ne;a.launch=a.bounds+2*(a.ne+1);a.end=a.launch+6*a.ne;
    return true;
}
inline bool stock(const Words& x,Words& y){
    Layout a{};if(!layout(x,a))return false;
    const auto NE=a.ne,K=a.k,P=a.p;uint64_t n_slot=0;std::vector<uint8_t> seen(P);
    auto rows=[&](uint64_t e){return x[a.starts+e+1]-x[a.starts+e];};
    for(uint64_t e=0;e<NE;++e){
        const auto lo=x[a.starts+e],hi=x[a.starts+e+1],p=x[a.pos+e],pr=x[a.present+e];
        if(lo>hi||hi>P||hi-lo>a.cap||pr>1||(!pr&&p!=missing)||(!a.z&&pr&&p==missing))return false;
        // Actual ring_start stages in ascending expert order with no holes, including zero-row experts.
        if(p!=missing){if(p!=n_slot||p>=a.ring_cap)return false;++n_slot;}
        uint64_t prev=missing;
        for(auto i=lo;i<hi;++i){auto q=x[a.pairs+i];if(q>=P||seen[q]||(prev!=missing&&q<=prev))return false;seen[q]=1;prev=q;}
    }
    y.assign(a.end,missing);y[0]=1;y[1]=marker;y[2]=y[3]=y[4]=y[5]=y[6]=0;y[7]=n_slot;y[8]=0;
    uint64_t at=0,pc=0,ac=0;
    std::vector<uint64_t> by_place(n_slot,missing);
    for(uint64_t e=0;e<NE;++e){
        if(x[a.present+e]){
            if(x[a.pos+e]!=missing)by_place[x[a.pos+e]]=e;
            if(rows(e)){if(a.z)y[a.active+ac++]=e;for(auto i=x[a.starts+e];i<x[a.starts+e+1];++i){auto q=x[a.pairs+i];y[a.tok+at]=q/K;y[a.map+q]=at++;}}
        }else if(rows(e)){if(!a.share)return false;y[a.peer+pc++]=e;}
    }
    y[2]=at;y[3]=pc;y[4]=ac;
    for(uint64_t j=0;j<pc;++j){auto e=y[a.peer+j];for(auto i=x[a.starts+e];i<x[a.starts+e+1];++i)y[a.map+x[a.pairs+i]]=at++;}
    y[8]=at;
    uint64_t r=0,nb=0,nl=0,i=0,limit=a.z?ac:n_slot;
    while(i<limit){
        uint64_t first=i,count=0,sum=0,mx=0,b0=nb;y[a.bounds+nb++]=0;
        while(i<limit&&count<16){auto e=a.z?y[a.active+i]:by_place[i];auto c=e==missing?0:rows(e);
            if(count&&sum+c>a.cap)break;
            sum+=c;mx=std::max(mx,c);y[a.bounds+nb++]=sum;++count;++i;
        }
        if(sum){const auto j=a.launch+6*nl++;y[j]=first;y[j+1]=count;y[j+2]=r;y[j+3]=sum;y[j+4]=mx;y[j+5]=b0;}
        r+=sum;
    }
    if(r!=y[2]||nb>2*(NE+1)||nl>NE)return false;
    y[5]=nl;y[6]=nb;
    return true;
}
bool enabled();
bool blood(const Words&,const Words&,Words&);
uint64_t calls();
void note_consumed();
inline bool plan(const Words& x,Words& y){
    Words expected;if(!stock(x,expected))return false;
    if(enabled()&&blood(x,expected,y))return true;
    y=std::move(expected);return true;
}
}
