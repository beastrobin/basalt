// Actual FileReads consumer and producer: sentinel/mark ordering, real pack,
// duplicate rows, failed/reset batch and deterministic acquire-snapshot race.
#include "basalt/core/file_reads.hpp"
#include "basalt/core/m322_blood_filedreads_consumer.hpp"
#include "basalt/platform/file.hpp"
#include <windows.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>
using basalt::core::FileReads;
namespace m=basalt::core::m322;
namespace p=basalt::platform;
using S=FileReads::State;using A=FileReads::ReadState;
int main(int argc,char**argv){
    const char* fault=argc>1?argv[1]:"none";
    const bool race=!strcmp(fault,"race");
    SetEnvironmentVariableA("M322_FAULT",race?"none":fault);
    int bad=0,checks=0;
    auto check=[&](const char* name,bool good){++checks;if(!good){++bad;std::printf("FAIL %s\n",name);}};
    const std::string path="m322-real-pack.bin";std::vector<uint8_t> data(700*1024);
    for(size_t i=0;i<data.size();i++)data[i]=uint8_t(i*17+(i>>8));
    int fd=p::open_write_utf8(path);if(fd<0||!p::pwrite_all(fd,data.data(),data.size(),0))return 2;
    p::close_fd(fd);
    fd=p::open_fd_utf8(path);if(fd<0)return 2;
    auto run=[&](bool gate){
        _putenv_s("BLOOD_M322_FILEREADS_CONSUMER",gate?"1":"0");
        FileReads static_read;
        // Inactive indices may be arbitrary, and marks after the first failure
        // must not be touched even if their indices are invalid.
        {
            A states[3]{S::Ready,S::Failed,S::Ready};
            int ix[5]={0,INT_MIN,1,INT_MAX,2};
            bool reading[5]={true,false,true,true,true}, landed[5]={false,true,true,true,true};
            int n=static_read.next_landed(states,ix,reading,landed,5,3);
            check("failure prefix",n==-1&&!reading[0]&&landed[0]&&!reading[1]&&!landed[1]&&
                  reading[2]&&!landed[2]&&reading[3]&&landed[3]&&reading[4]&&landed[4]);
        }
        {
            bool reading[3]={false,false,false},landed[3]={true,true,true};
            check("all inactive nullptr",static_read.next_landed(nullptr,nullptr,reading,landed,3,0)==0&&
                  !landed[0]&&!landed[1]&&!landed[2]);
        }
        {
            A states[1]{S::Ready};int ix[3]={0,-1,INT_MAX};
            bool reading[3]={true,true,true},landed[3]={false,true,true};
            check("invalid active negative",static_read.next_landed(states,ix,reading,landed,3,1)==-1&&
                  !reading[0]&&landed[0]&&reading[1]&&!landed[1]&&landed[2]);
            ix[1]=99;reading[0]=true;landed[0]=false;landed[1]=true;
            check("invalid active high",static_read.next_landed(states,ix,reading,landed,3,1)==-1&&
                  !reading[0]&&landed[0]&&reading[1]&&!landed[1]&&landed[2]);
        }
        {
            bool reading[2]={false,true},landed[2]={true,true};
            check("null active state/index",static_read.next_landed(nullptr,nullptr,reading,landed,2,0)==-1&&
                  !landed[0]&&!landed[1]&&reading[1]);
        }
        {
            A states[1]{S::Ready};int ix[64]{};bool reading[64]{},landed[64]{};
            for(int& v:ix)v=INT_MIN;ix[63]=0;reading[63]=true;
            check("bit63 ready mask",static_read.next_landed(states,ix,reading,landed,64,1)==1&&
                  !reading[63]&&landed[63]&&!landed[0]);
        }
        {
            A st[1]{S::Ready};int ix[65]{};bool reading[65]{},landed[65]{};
            for(int& v:ix)v=INT_MIN;ix[64]=0;reading[64]=true;
            auto before=m::m322_calls();
            check("n>64 stock only",static_read.next_landed(st,ix,reading,landed,65,1)==1&&
                  landed[64]&&!reading[64]&&m::m322_calls()==before);
            check("empty and negative",static_read.next_landed(nullptr,nullptr,nullptr,nullptr,0,0)==0&&
                  static_read.next_landed(nullptr,nullptr,nullptr,nullptr,-1,0)==0);
            check("null marks",static_read.next_landed(st,ix,nullptr,landed,1,1)==-1);
        }
        // Real async FileReads producer. Multiple marks may share one
        // blob; once Ready (acquire), check actual bytes immediately.
        {
            FileReads r;std::string err;if(!r.open(path,fd,err,p::FileCache::Use))std::abort();
            std::array<A,3> states{};
            const uint64_t off[3]={17,320*1024,600*1024};
            const size_t len[3]={300*1024,4096,32768};
            std::array<std::vector<uint8_t>,3> dst;
            std::vector<FileReads::Blob> blobs;
            for(int i=0;i<3;i++){dst[i].resize(len[i]);blobs.push_back({off[i],len[i],dst[i].data(),&states[i]});}
            r.start(blobs);
            int ix[5]={0,1,1,2,INT_MIN};bool reading[5]={true,true,true,true,false},landed[5]{};
            int seen[5]{},count=0,n=0;bool good=true;
            while((n=r.next_landed(states.data(),ix,reading,landed,5,states.size()))>0){
                int now=0;
                for(int i=0;i<5;i++)if(landed[i]){
                    ++now;++seen[i];
                    if(i==4||reading[i]||!std::equal(dst[ix[i]].begin(),dst[ix[i]].end(),data.begin()+off[ix[i]]))good=false;
                }
                good &= now==n;count+=n;
            }
            check("real producer duplicates consume once",good&&n==0&&count==4&&seen[0]==1&&seen[1]==1&&seen[2]==1&&seen[3]==1&&seen[4]==0&&r.wait(err));
            // Real failed EOF blob, stable after drain; prefix marks must
            // reflect earlier ready, stop at failure, suffix untouched.
            std::vector<uint8_t> good0(4096),bad1(4096),good2(4096);
            r.start({{0,4096,good0.data(),&states[0]},{data.size()-100,4096,bad1.data(),&states[1]},
                     {4096,4096,good2.data(),&states[2]}});
            bool wait=r.wait(err);
            int fi[4]={0,1,INT_MAX,2};bool fr[4]={true,true,true,true},fl[4]={false,true,true,true};
            check("actual EOF failure and prefix",!wait&&states[0].load()==S::Ready&&states[1].load()==S::Failed&&
                  states[2].load()==S::Ready&&r.next_landed(states.data(),fi,fr,fl,4,states.size())==-1&&
                  !fr[0]&&fl[0]&&fr[1]&&!fl[1]&&fr[2]&&fl[2]&&fr[3]&&fl[3]);
            // Reuse failed state for next batch. Actual wait_one observes
            // ready release, then marks consume it exactly once.
            r.start({{8192,4096,bad1.data(),&states[1]}});
            bool one=r.wait_one(states[1],err);int single[1]={1};bool left[1]={true},done[1]={false};
            check("reset failed state next actual batch",one&&r.next_landed(states.data(),single,left,done,1,states.size())==1&&
                  done[0]&&!left[0]&&r.wait(err)&&std::equal(bad1.begin(),bad1.end(),data.begin()+8192));
            A pending{S::Pending};int idx[1]={0};bool rr[1]={true},ll[1]={true};
            check("done but pending cannot hang",r.next_landed(&pending,idx,rr,ll,1,1)==-1&&!ll[0]&&rr[0]);
        }
    };
    run(false);run(true);
    auto h=GetModuleHandleW(L"blood_m193.dll");
    auto cnt=h?reinterpret_cast<uint64_t(*)(int)>(GetProcAddress(h,"fault_count")):nullptr;
    if(race){
        // Force publication between the one acquired snapshot and ABI
        // rejection; the actor uses a REAL FileReads producer. Here the
        // consumer has a ready mark already, so no cross-object wait.
        using W=bool(*)();using V=void(*)();
        auto wait_hook=h?reinterpret_cast<W>(GetProcAddress(h,"wait_race")):nullptr;
        auto release=h?reinterpret_cast<V>(GetProcAddress(h,"release_race")):nullptr;
        if(!wait_hook||!release)return 2;
        FileReads producer,consumer;std::string err;
        if(!producer.open(path,fd,err,p::FileCache::Use))return 2;
        A states[2]{};std::vector<uint8_t> first(4096),second(4096);
        producer.start({{0,4096,first.data(),&states[0]}});
        if(!producer.wait(err))return 2;
        states[1].store(S::Pending,std::memory_order_relaxed);
        SetEnvironmentVariableA("M322_FAULT","race");_putenv_s("BLOOD_M322_FILEREADS_CONSUMER","1");
        std::atomic<bool> actor_ok{false};
        std::thread actor([&]{
            if(wait_hook()){
                std::string e;producer.start({{4096,4096,second.data(),&states[1]}});
                actor_ok.store(producer.wait(e),std::memory_order_release);
            }
            release();
        });
        int ix[2]={0,1};bool reading[2]={true,true},landed[2]{};
        const int one=consumer.next_landed(states,ix,reading,landed,2,2);
        actor.join();
        check("rejected ABI uses same snapshot after actual publication",actor_ok.load(std::memory_order_acquire)&&
              states[1].load(std::memory_order_acquire)==S::Ready&&one==1&&landed[0]&&!landed[1]&&!reading[0]&&reading[1]);
        SetEnvironmentVariableA("M322_FAULT","none");
        check("next sweep observes new Ready exactly once",consumer.next_landed(states,ix,reading,landed,2,2)==1&&
              landed[1]&&!reading[1]&&std::equal(second.begin(),second.end(),data.begin()+4096));
    }
    p::close_fd(fd);p::remove_file(path);
    const auto tries=cnt?cnt(0):0,injected=cnt?cnt(1):0,accepted=m::m322_calls();
    if(!strcmp(fault,"none")){if(!accepted||(cnt&&accepted!=tries))++bad;}
    else if(!strcmp(fault,"missing")||!strcmp(fault,"compile-disabled")){if(h||accepted)++bad;}
    else if(race){if(injected!=1||!accepted||accepted>=tries)++bad;}
    else if(!strcmp(fault,"thread")){if(tries||accepted)++bad;}
    else if(!injected||accepted)++bad;
    std::printf("M322 actual %s checks=%d bad=%d attempted=%llu injected=%llu accepted=%llu\n",fault,checks,bad,
                (unsigned long long)tries,(unsigned long long)injected,(unsigned long long)accepted);
    return bad!=0;
}
