// Private Loader handle cache. This is the actual CPU owner used by
// Loader::Impl; the Blood ABI receives only measured descriptor outcomes.
#pragma once
#include "basalt/core/m320_blood_loader_file_open.hpp"
#include "basalt/platform/file.hpp"
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <utility>

namespace basalt::core::loader_file_cache {
struct PlatformFiles {
    static int direct(int fd){return platform::open_unbuffered(fd);}
    static int direct(const std::string& path){return platform::open_unbuffered(path);}
    static int buffered(const std::string& path){return platform::open_fd_utf8(path);}
    static void close(int fd){platform::close_fd(fd);}
};

inline m320::OpenPlan decide(bool has_fd,bool allow_direct,bool cached,bool direct_ok,bool buffered_ok) {
#if defined(BLOOD_M320_LOADER_FILE_OPEN) && BLOOD_M320_LOADER_FILE_OPEN
    m320::OpenPlan p;
    if(m320::loader_file_open_plan(has_fd,allow_direct,cached,direct_ok,buffered_ok,p))return p;
#else
    (void)allow_direct;
#endif
    const bool failed=!direct_ok&&!buffered_ok;
    return {true,0,uint64_t(has_fd),uint64_t(!has_fd),uint64_t(failed),
            uint64_t(!failed),uint64_t(!direct_ok),uint64_t(cached)};
}

template<class IO=PlatformFiles>
class Cache {
public:
    struct Handle {
        int direct=-1,buffered=-1;
        bool owns_buffered=true;
        std::shared_ptr<const platform::OpenedFile> owner;
        Handle()=default;
        Handle(const Handle&)=delete;
        Handle& operator=(const Handle&)=delete;
        Handle(Handle&& x) noexcept :
            direct(std::exchange(x.direct,-1)),buffered(std::exchange(x.buffered,-1)),
            owns_buffered(x.owns_buffered),owner(std::move(x.owner)) {}
        Handle& operator=(Handle&&)=delete;
        ~Handle() {
            // Direct is always a distinct Loader-owned descriptor. The
            // defensive equality check never closes a borrowed descriptor.
            if(direct>=0&&direct!=buffered)IO::close(direct);
            if(buffered>=0&&owns_buffered)IO::close(buffered);
        }
    };
    Cache()=default;
    Cache(const Cache&)=delete;
    Cache& operator=(const Cache&)=delete;
    ~Cache(){while(!files_.empty())files_.erase(files_.begin());}

    // Keep only path opens and exact owner-backed descriptors across runs.
    // Ownerless caller descriptors are borrowed for this run; the caller
    // may close/reuse their numeric value once run returns. Erasing the
    // associated direct handle prevents a stale file read in the next run.
    class RunScope {
        Cache& cache_;
    public:
        explicit RunScope(Cache& c):cache_(c){}
        RunScope(const RunScope&)=delete;
        RunScope& operator=(const RunScope&)=delete;
        ~RunScope(){cache_.release_borrowed();}
    };
    [[nodiscard]] RunScope run_scope(){return RunScope(*this);}
    size_t size()const{return files_.size();}

    bool open(const std::string& path,int fd,const std::shared_ptr<const platform::OpenedFile>& owner,
              bool allow_direct,Handle*& out,bool& all_direct,std::string& err) {
        out=nullptr;
        const bool has_fd=fd>=0;
        // Only an owner of THIS descriptor pins its integer identity.
        if(owner&&(!has_fd||owner->fd()!=fd)){
            err="load plan: caller descriptor does not match its file owner";
            return false;
        }
        const Key key{path,fd,bool(owner),allow_direct};
        auto it=files_.find(key);
        if(it!=files_.end()){
            Handle& f=it->second;
            const auto plan=decide(has_fd,allow_direct,true,f.direct>=0,f.buffered>=0);
            // Cache hits issue no IO and never change descriptor ownership.
            if(!plan.cache_hit||!plan.open_ok||plan.both_failed||
               plan.owns_buffered!=uint64_t(f.owns_buffered)){
                err="load plan: inconsistent cached file handle";
                return false;
            }
            if(plan.all_direct_broken)all_direct=false;
            out=&f;
            return true;
        }
        Handle f;
        // Arm local ownership before any open (including exception paths).
        f.owns_buffered=!has_fd;
        if(has_fd){
            f.owner=owner;
            f.direct=allow_direct?IO::direct(fd):-1;
            f.buffered=fd;
        }else{
            // Preserve stock actual direct-first, ordinary-open second.
            f.direct=allow_direct?IO::direct(path):-1;
            f.buffered=IO::buffered(path);
        }
        const auto plan=decide(has_fd,allow_direct,false,f.direct>=0,f.buffered>=0);
        if(plan.both_failed||!plan.open_ok){
            err="cannot open "+(has_fd?"fd:"+std::to_string(fd):path);
            return false; // local RAII owner closes only owned handles
        }
        f.owns_buffered=plan.owns_buffered!=0;
        // Move-only handle ensures a failed emplace cannot leak or
        // double-close descriptors. Commit cumulative invariant only after
        // successful insertion (failed opens never enter the cache).
        it=files_.emplace(key,std::move(f)).first;
        if(plan.all_direct_broken)all_direct=false;
        out=&it->second;
        return true;
    }

private:
    using Key=std::tuple<std::string,int,bool,bool>;
    std::map<Key,Handle> files_;
    void release_borrowed(){
        for(auto it=files_.begin();it!=files_.end();){
            if(std::get<1>(it->first)>=0&&!std::get<2>(it->first))it=files_.erase(it);
            else ++it;
        }
    }
};
}
