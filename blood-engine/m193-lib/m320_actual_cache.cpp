// Exact Loader file cache used by Loader::Impl, CPU real-descriptor fixture.
// TrackingIO forwards real platform operations and records their order.
#include "core/loader_file_cache.hpp"
#include "basalt/platform/memory.hpp"
#include <windows.h>
#include <io.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>
using namespace basalt::core;
namespace p=basalt::platform;
namespace fc=basalt::core::loader_file_cache;
struct TrackingIO {
    static inline std::string trace;
    static inline std::vector<int> closed;
    static inline bool fail_direct=false,fail_buffer=false,throw_buffer=false;
    static inline HANDLE most_recent_direct=INVALID_HANDLE_VALUE;
    static int direct(int fd){
        trace+='F';
        int r=fail_direct?-1:p::open_unbuffered(fd);
        if(r>=0)most_recent_direct=reinterpret_cast<HANDLE>(_get_osfhandle(r));
        return r;
    }
    static int direct(const std::string& path){
        trace+='D';
        int r=fail_direct?-1:p::open_unbuffered(path);
        if(r>=0)most_recent_direct=reinterpret_cast<HANDLE>(_get_osfhandle(r));
        return r;
    }
    static int buffered(const std::string& path){
        trace+='B';
        if(throw_buffer)throw std::runtime_error("fixture buffer open exception");
        return fail_buffer?-1:p::open_fd_utf8(path);
    }
    static void close(int fd){trace+='X';closed.push_back(fd);p::close_fd(fd);}
    static void reset(){trace.clear();closed.clear();fail_direct=fail_buffer=throw_buffer=false;most_recent_direct=INVALID_HANDLE_VALUE;}
};
using Cache=fc::Cache<TrackingIO>;
bool alive(HANDLE h){DWORD flags=0;return h!=INVALID_HANDLE_VALUE&&GetHandleInformation(h,&flags);}
HANDLE native(int fd){return fd>=0?reinterpret_cast<HANDLE>(_get_osfhandle(fd)):INVALID_HANDLE_VALUE;}
bool bytes(int fd,uint8_t value){
    auto* buf=static_cast<uint8_t*>(p::alloc_aligned(4096,4096));
    if(!buf)return false;
    bool ok=fd>=0&&p::pread_all(fd,buf,4096,0)&&std::all_of(buf,buf+4096,[&](uint8_t b){return b==value;});
    p::free_aligned(buf);return ok;
}
bool make(const std::string& path,uint8_t value){
    int fd=p::open_write_utf8(path);if(fd<0)return false;
    std::vector<uint8_t> b(4096,value);bool ok=p::pwrite_all(fd,b.data(),b.size(),0);p::close_fd(fd);return ok;
}
int main(int argc,char**argv){
    const char* name=argc>1?argv[1]:"none";
    SetEnvironmentVariableA("M320_FAULT",name);
    const std::string a="m320-a.bin",b="m320-b.bin",missing="m320-retry.bin";
    if(!make(a,0xA1)||!make(b,0xB2))return 2;
    int bad=0,cases=0;
    auto check=[&](const char* label,bool good){
        ++cases;if(!good){++bad;std::printf("FAIL %s trace=%s\n",label,TrackingIO::trace.c_str());}
    };
    struct RunResult{std::vector<std::string> traces;};
    auto run=[&](bool gate){
        _putenv_s("BLOOD_M320_LOADER_FILE_OPEN",gate?"1":"0");
        RunResult rr;
        // Real raw fd reuse across Loader::run scopes. Validate actual bytes
        // from BOTH descriptors, not just a cache-hit flag or numeric fd.
        TrackingIO::reset();
        {
            Cache c;bool all=true;std::string err;Cache::Handle* h=nullptr,*same=nullptr;
            int fd=p::open_fd_utf8(a);if(fd<0)std::abort();
            HANDLE direct=INVALID_HANDLE_VALUE,raw=native(fd);
            {
                auto scope=c.run_scope();
                bool ok=c.open("",fd,{},true,h,all,err);
                check("raw A direct/buffer ownership",ok&&h&&!h->owns_buffered&&h->buffered==fd&&
                      h->direct>=0&&bytes(h->direct,0xA1)&&bytes(h->buffered,0xA1));
                direct=h?native(h->direct):INVALID_HANDLE_VALUE;
                check("within-run raw cache hit",c.open("",fd,{},true,same,all,err)&&same==h&&TrackingIO::trace=="F");
            }
            check("scope closes only raw direct",c.size()==0&&!alive(direct)&&alive(raw)&&bytes(fd,0xA1)&&TrackingIO::trace=="FX"&&all);
            p::close_fd(fd);
            const int recycled=p::open_fd_utf8(b);
            check("numeric fd reused",recycled==fd);
            if(recycled<0)std::abort();
            HANDLE direct_b=INVALID_HANDLE_VALUE;
            {
                auto scope=c.run_scope();
                bool ok=c.open("",recycled,{},true,h,all,err);
                check("recycled raw reads B not A",ok&&h&&h->direct>=0&&bytes(h->direct,0xB2)&&bytes(h->buffered,0xB2)&&TrackingIO::trace=="FXF");
                direct_b=h?native(h->direct):INVALID_HANDLE_VALUE;
            }
            check("B direct released, caller still open",!alive(direct_b)&&bytes(recycled,0xB2)&&c.size()==0&&TrackingIO::trace=="FXFX");
            p::close_fd(recycled);
        }
        rr.traces.push_back(TrackingIO::trace);

        // Early failure after opening a raw descriptor also exits the run
        // scope. Neither a failed subsequent open nor error return leaks it.
        TrackingIO::reset();
        {
            Cache c;bool all=true;std::string err;int fd=p::open_fd_utf8(a);
            if(fd<0)std::abort();
            HANDLE direct=INVALID_HANDLE_VALUE;
            auto failed_run=[&] {
                auto scope=c.run_scope();Cache::Handle* h=nullptr;
                if(!c.open("",fd,{},true,h,all,err))return false;
                direct=native(h->direct);
                p::remove_file(missing);
                return c.open(missing,-1,{},true,h,all,err);
            };
            check("early failed second open releases raw",!failed_run()&&c.size()==0&&!alive(direct)&&
                  bytes(fd,0xA1)&&all&&TrackingIO::trace=="FDBX");
            p::close_fd(fd);
        }
        rr.traces.push_back(TrackingIO::trace);

        // Owner-backed exact descriptor stays cached across runs and retains
        // owner after the plan releases its shared_ptr; close it only at cache destruction.
        TrackingIO::reset();
        std::weak_ptr<const p::OpenedFile> weak;
        HANDLE old_raw=INVALID_HANDLE_VALUE,old_direct=INVALID_HANDLE_VALUE;
        {
            Cache c;bool all=true;std::string err;Cache::Handle* h=nullptr,*same=nullptr;
            auto owner=p::OpenedFile::open(a);if(!owner)std::abort();
            weak=owner;const int fd=owner->fd();old_raw=native(fd);
            {
                auto scope=c.run_scope();
                check("owner initial",c.open("",fd,owner,true,h,all,err)&&h&&h->direct>=0&&!h->owns_buffered&&bytes(h->direct,0xA1));
                old_direct=h?native(h->direct):INVALID_HANDLE_VALUE;
            }
            owner.reset();
            check("owner retained across runs",!weak.expired()&&c.size()==1&&alive(old_raw)&&alive(old_direct));
            {
                auto scope=c.run_scope();auto held=weak.lock();
                check("owner cache hit",held&&c.open("",fd,held,true,same,all,err)&&same==h&&TrackingIO::trace=="F");
                int unrelated=p::open_fd_utf8(b);Cache::Handle* mismatch=same;
                check("owner mismatched descriptor refusal",unrelated>=0&&!c.open("",unrelated,held,true,mismatch,all,err)&&
                      mismatch==nullptr&&c.size()==1&&TrackingIO::trace=="F");
                if(unrelated>=0)p::close_fd(unrelated);
            }
        }
        check("owner destruction closes direct and owned owner fd",weak.expired()&&!alive(old_raw)&&!alive(old_direct)&&TrackingIO::trace=="FX");
        rr.traces.push_back(TrackingIO::trace);

        // Path cache remains a snapshot across runs (stock); allow_direct
        // participates in the key and a buffered-only successful open stays
        // visible in the cumulative all_direct invariant.
        TrackingIO::reset();
        HANDLE pd=INVALID_HANDLE_VALUE,pb=INVALID_HANDLE_VALUE,other=INVALID_HANDLE_VALUE;
        {
            Cache c;bool all=true;std::string err;Cache::Handle* h=nullptr,*same=nullptr,*cached=nullptr;
            {
                auto scope=c.run_scope();
                check("path direct then buffer",c.open(a,-1,{},true,h,all,err)&&h&&h->owns_buffered&&h->direct>=0&&
                      bytes(h->direct,0xA1)&&bytes(h->buffered,0xA1)&&TrackingIO::trace=="DB");
                pd=h?native(h->direct):INVALID_HANDLE_VALUE;pb=h?native(h->buffered):INVALID_HANDLE_VALUE;
            }
            {
                auto scope=c.run_scope();
                check("path cached across runs",c.open(a,-1,{},true,same,all,err)&&same==h&&TrackingIO::trace=="DB");
                check("separate cached mode",c.open(a,-1,{},false,cached,all,err)&&cached&&cached!=h&&cached->direct<0&&
                      cached->owns_buffered&&bytes(cached->buffered,0xA1)&&!all&&TrackingIO::trace=="DBB");
                other=cached?native(cached->buffered):INVALID_HANDLE_VALUE;
                check("all_direct remains false on hit",c.open(a,-1,{},true,same,all,err)&&!all&&TrackingIO::trace=="DBB");
            }
            check("path owners survive scope",c.size()==2&&alive(pd)&&alive(pb)&&alive(other));
        }
        check("all path-owned handles closed",!alive(pd)&&!alive(pb)&&!alive(other)&&TrackingIO::trace=="DBBXXX");
        rr.traces.push_back(TrackingIO::trace);

        // A pathname replacement AFTER both roles were opened retains the
        // original file snapshot as stock does; a fresh Loader/cache sees
        // the new path. This is different from unsafe recycled raw fd.
        TrackingIO::reset();
        {
            const std::string path="m320-snapshot.bin",old="m320-snapshot-old.bin";
            p::remove_file(old);
            if(!make(path,0xD4))std::abort();
            {
                Cache c;bool all=true;std::string err;Cache::Handle* h=nullptr,*same=nullptr;
                {
                    auto scope=c.run_scope();
                    check("snapshot initial",c.open(path,-1,{},true,h,all,err)&&h&&bytes(h->direct,0xD4)&&bytes(h->buffered,0xD4));
                }
                check("path replacement",p::rename_replace(path,old)&&make(path,0xE5));
                {
                    auto scope=c.run_scope();
                    check("cached snapshot remains consistent",c.open(path,-1,{},true,same,all,err)&&same==h&&
                          bytes(same->direct,0xD4)&&bytes(same->buffered,0xD4)&&TrackingIO::trace=="DB");
                }
                int fresh=p::open_fd_utf8(path);
                check("new file differs from cached snapshot",fresh>=0&&bytes(fresh,0xE5));
                if(fresh>=0)p::close_fd(fresh);
            }
            p::remove_file(path);p::remove_file(old);
        }
        rr.traces.push_back(TrackingIO::trace);

        // Both fail: not cached, all_direct unchanged; retry after create.
        TrackingIO::reset();
        {
            p::remove_file(missing);Cache c;bool all=true;std::string err;Cache::Handle* h=nullptr;
            auto scope=c.run_scope();
            check("failed open no negative cache",!c.open(missing,-1,{},true,h,all,err)&&!h&&c.size()==0&&all&&TrackingIO::trace=="DB");
            check("create then retry",make(missing,0xC3)&&c.open(missing,-1,{},true,h,all,err)&&h&&
                  h->direct>=0&&bytes(h->direct,0xC3)&&TrackingIO::trace=="DBDB");
        }
        p::remove_file(missing);rr.traces.push_back(TrackingIO::trace);

        // Real buffered file when direct open is refused; real direct-only
        // file when ordinary open is refused, including EOF failure.
        TrackingIO::reset();
        {
            Cache c;bool all=true;std::string err;Cache::Handle* h=nullptr;
            auto scope=c.run_scope();
            TrackingIO::fail_direct=true;
            check("direct refused cached opens",c.open(a,-1,{},true,h,all,err)&&h&&h->direct<0&&bytes(h->buffered,0xA1)&&!all);
            TrackingIO::fail_direct=false;TrackingIO::fail_buffer=true;
            check("direct only",c.open(b,-1,{},true,h,all,err)&&h&&h->direct>=0&&h->buffered<0&&bytes(h->direct,0xB2)&&!all);
            auto* buf=static_cast<uint8_t*>(p::alloc_aligned(4096,4096));if(!buf)std::abort();
            check("short read no cached fd",h&&p::pread(h->direct,buf,4096,4096)==0&&c.size()==2&&!all);
            p::free_aligned(buf);
        }
        rr.traces.push_back(TrackingIO::trace);

        // Throw after first actual open, before cache insertion: local RAII
        // closes only the direct descriptor even during stack unwinding.
        TrackingIO::reset();
        {
            Cache c;bool all=true;std::string err;Cache::Handle* h=nullptr;
            auto scope=c.run_scope();TrackingIO::throw_buffer=true;bool threw=false;
            try{c.open(a,-1,{},true,h,all,err);}catch(const std::runtime_error&){threw=true;}
            check("exception closes partial open",threw&&c.size()==0&&!h&&all&&!alive(TrackingIO::most_recent_direct)&&TrackingIO::trace=="DBX");
        }
        rr.traces.push_back(TrackingIO::trace);
        // Actual default production specialization, not just tracking one.
        {
            fc::Cache<> c;bool all=true;std::string err;fc::Cache<>::Handle* h=nullptr;
            auto scope=c.run_scope();
            check("production specialization file",c.open(a,-1,{},true,h,all,err)&&h&&h->direct>=0&&bytes(h->direct,0xA1)&&bytes(h->buffered,0xA1));
        }
        return rr;
    };
    const auto off=run(false),on=run(true);
    check("OFF ON exact ordered open/close trace",off.traces==on.traces);
    p::remove_file(a);p::remove_file(b);
    auto h=GetModuleHandleW(L"blood_m193.dll");
    auto cnt=h?reinterpret_cast<uint64_t(*)(int)>(GetProcAddress(h,"fault_count")):nullptr;
    const auto tries=cnt?cnt(0):0,hit=cnt?cnt(1):0,injected=cnt?cnt(2):0,accepted=m320::m320_calls();
    if(!strcmp(name,"none")){if(!accepted||(cnt&&(accepted!=tries||!hit)))++bad;}
    else if(!strcmp(name,"missing")||!strcmp(name,"compile-disabled")){if(h||accepted)++bad;}
    else if(!strcmp(name,"hit")){if(!hit||!injected||!accepted||accepted>=tries)++bad;}
    else if(!strcmp(name,"thread")){if(tries||accepted)++bad;}
    else if(!injected||accepted)++bad;
    std::printf("M320 actual %s checks=%d bad=%d attempted=%llu cached=%llu injected=%llu accepted=%llu\n",name,cases,bad,
        (unsigned long long)tries,(unsigned long long)hit,(unsigned long long)injected,(unsigned long long)accepted);
    return bad!=0;
}
