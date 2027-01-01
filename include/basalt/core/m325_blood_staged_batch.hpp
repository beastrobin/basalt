#pragma once
// Checked v2 FileReads staged-batch ownership decision. IO and mutation remain
// in the FileReads owner. Current actual queue depth fixed to 96.
#include <array>
#include <cstdint>
#include <climits>
#include <algorithm>
namespace basalt::core::m325 {
constexpr size_t depth=96;
constexpr uint64_t version=2, marker=32503;
enum class Event:uint64_t {Refill,Completion,WaitFail};
enum class Status {Ok,Disabled,Unsupported,DllFail,ThreadFail,Trap,BloodErr,BadPlan,Exc};
using Input=std::array<uint64_t,8+3*depth>;
using Output=std::array<uint64_t,8+2*depth>;
struct Plan {
    uint64_t available=0,next=0,in_flight=0,count=0,range_start=0;
    std::array<uint64_t,depth> piece{},buffer{};
};
inline Input snapshot(Event ev,size_t n,int available,size_t next,int inflight,int completed,
                      const int* free_buf,const int* piece_of,const bool* active) {
    Input in{};
    in[0]=version;in[1]=uint64_t(ev);in[2]=n;in[3]=depth;in[4]=uint64_t(available);
    in[5]=next;in[6]=uint64_t(inflight);in[7]=uint64_t(completed);
    for(size_t b=0;b<depth;++b){
        if(b<size_t(available))in[8+b]=uint64_t(free_buf[b]);
        if(active[b]){in[8+depth+b]=uint64_t(piece_of[b]);in[8+2*depth+b]=1;}
    }
    return in;
}
inline bool stock(const Input& s,Output& out) {
    out={};
    const auto ev=s[1],n=s[2],avail=s[4],next=s[5],flight=s[6],comp=s[7];
    if(s[0]!=version||ev>2||n>INT_MAX||s[3]!=depth||avail>depth||
       next>n||flight>depth||avail+flight!=depth||(ev!=1&&comp!=0))return false;
    std::array<bool,depth> seen{};
    for(size_t j=0;j<depth;++j){
        const auto b=s[8+j];
        if(j>=avail){if(b!=0)return false;continue;}
        if(b>=depth||seen[b]||s[8+2*depth+b])return false;
        seen[b]=true;
    }
    size_t actual=0;
    for(size_t b=0;b<depth;++b){
        const auto a=s[8+2*depth+b],p=s[8+depth+b];
        if(a>1)return false;
        if(!a){if(p!=0||!seen[b])return false;continue;}
        if(seen[b]||p>=next)return false;
        for(size_t j=0;j<b;++j)if(s[8+2*depth+j]&&s[8+depth+j]==p)return false;
        ++actual;
    }
    if(actual!=flight)return false;
    out[1]=version;out[2]=avail;out[3]=next;out[4]=flight;
    if(ev==0){
        if(!avail||next==n)return false;
        const auto count=std::min(avail,n-next);
        out[2]=avail-count;out[3]=next+count;out[4]=flight+count;out[5]=count;
        for(size_t j=0;j<count;++j){out[8+2*j]=next+j;out[9+2*j]=s[8+avail-1-j];}
    }else if(ev==1){
        if(!flight||comp>=depth||!s[8+2*depth+comp])return false;
        out[2]=avail+1;out[4]=flight-1;out[5]=1;
        out[8]=s[8+depth+comp];out[9]=comp;
    }else{
        if(!flight)return false;
        out[2]=depth;out[3]=n;out[4]=0;out[6]=next;
        for(size_t b=0;b<depth;++b)if(s[8+2*depth+b]){
            const size_t j=size_t(out[5]++);
            out[8+2*j]=s[8+depth+b];out[9+2*j]=b;
        }
    }
    out[7]=marker;
    return true;
}
bool blood_enabled();
bool resolve(const Input&,Plan&);
Status last_status();
uint64_t calls();
}
