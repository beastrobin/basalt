// Private synchronous Loader IO helpers. These are the exact CPU code called
// by Loader::run; fd/staging/event ownership remains entirely with Loader.
#pragma once
#include "basalt/core/m319_blood_loader_read.hpp"
#include "basalt/platform/file.hpp"
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <limits>

namespace basalt::core::loader_read_io {
constexpr uint64_t align=4096;
constexpr uint64_t file_max=uint64_t(std::numeric_limits<int64_t>::max());
inline bool file_range(uint64_t pos,uint64_t n) {
    return pos<=file_max && n<=file_max-pos;
}
struct PlatformReads {
    static int64_t pread(int fd,void* dst,size_t n,uint64_t off) {
        return platform::pread(fd,dst,n,off);
    }
    static bool pread_all(int fd,void* dst,uint64_t n,uint64_t off) {
        return platform::pread_all(fd,dst,n,off);
    }
};
inline bool address_range(const uint8_t* p,uint64_t n) {
    return (!n||p) && n<=std::numeric_limits<size_t>::max() &&
           n<=std::numeric_limits<uintptr_t>::max()-reinterpret_cast<uintptr_t>(p);
}

// Staged reads can round out up to one page at either end. Caller supplies
// the actual slot capacity (cap+2*align), not a length from the Blood result.
template<class IO=PlatformReads>
inline const uint8_t* read_staged(int direct,int cached,uint8_t* buf,uint64_t capacity,
                                  uint64_t pos,uint64_t n,std::atomic<uint64_t>& buffered) {
    if(!buf||!file_range(pos,n)||!address_range(buf,capacity)||n>capacity)return nullptr;
    const uint64_t a0=pos-pos%align,end=pos+n;
    const uint64_t pad=(align-end%align)%align;
    if(pad>file_max-end)return nullptr;
    const uint64_t a1=end+pad,need=end-a0;
    uint64_t got=0;
    if(direct>=0) {
        if(a1-a0>capacity)return nullptr;
        while(got<need) {
            const auto left=a1-a0-got;
            const int64_t r=IO::pread(direct,buf+got,(size_t)left,a0+got);
            if(r<0&&errno==EINTR)continue;
            if(r<=0)break;
            if(uint64_t(r)>left)return nullptr;
            got+=uint64_t(r);
        }
    }
#if defined(BLOOD_M319_LOADER_READ) && BLOOD_M319_LOADER_READ
    if(m319_loader::blood_enabled()) {
        m319_loader::ReadTraj t;
        if(m319_loader::loader_read_resolve(pos,n,align,direct>=0,cached>=0,0,got,t)) {
            if(!t.success)return nullptr;  // verified stock refusal, not failed ABI
            if(t.direct_complete)return buf+t.return_off;
            if(IO::pread_all(cached,buf+t.fallback_dst_off,t.fallback_len,t.fallback_file_off)) {
                buffered.fetch_add(t.counter_delta);
                return buf+t.return_off;
            }
            return nullptr;  // already issued this retry; never duplicate it
        }
        // ABI rejected: stock decision from the existing direct-read result.
    }
#endif
    if(direct>=0&&got>=need)return buf+(pos-a0);
    if(cached>=0&&IO::pread_all(cached,buf,n,pos)){buffered.fetch_add(n);return buf;}
    return nullptr;
}

template<class IO=PlatformReads>
inline bool read_direct(int direct,int cached,uint8_t* dst,uint64_t pos,uint64_t n,
                        std::atomic<uint64_t>& buffered) {
    if(!file_range(pos,n)||!address_range(dst,n))return false;
    uint64_t done=0;
    if(direct>=0) {
        while(done<n) {
            const uint64_t left=n-done;
            const int64_t r=IO::pread(direct,dst+done,(size_t)left,pos+done);
            if(r<0&&errno==EINTR)continue;
            if(r<=0)break;
            if(uint64_t(r)>left)return false;
            // Preserve stock: a non-aligned short intermediate read is not
            // counted in done, and its whole remainder is re-read from cache.
            if(uint64_t(r)%align!=0&&uint64_t(r)<left)break;
            done+=uint64_t(r);
        }
    }
#if defined(BLOOD_M319_LOADER_READ) && BLOOD_M319_LOADER_READ
    if(m319_loader::blood_enabled()) {
        m319_loader::ReadTraj t;
        if(m319_loader::loader_read_resolve(pos,n,align,direct>=0,cached>=0,1,done,t)) {
            if(!t.success)return false;
            if(t.direct_complete)return true;
            if(IO::pread_all(cached,dst+t.fallback_dst_off,t.fallback_len,t.fallback_file_off)) {
                buffered.fetch_add(t.counter_delta);
                return true;
            }
            return false;
        }
    }
#endif
    if(done>=n)return true;
    if(cached>=0&&IO::pread_all(cached,dst+done,n-done,pos+done)) {
        buffered.fetch_add(n-done);return true;
    }
    return false;
}
}
