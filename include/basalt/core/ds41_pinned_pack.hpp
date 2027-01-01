#pragma once
#include "basalt/core/ds41_profile.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#ifdef _WIN32
#include <windows.h>
#include <io.h>
#endif
namespace basalt::ds41_profile {
#ifdef _WIN32
// Hold a read-only handle that refuses concurrent write/delete opens throughout
// the worker lifetime. Bounded metadata reads only; an actual plan/loader must
// also reopen read-only. The fixed hashes are not a whole-weight integrity claim.
class PackPin {
    HANDLE h_=INVALID_HANDLE_VALUE;
public:
    PackPin()=default;PackPin(const PackPin&)=delete;PackPin& operator=(const PackPin&)=delete;
    ~PackPin(){if(h_!=INVALID_HANDLE_VALUE)CloseHandle(h_);}
    bool same(const std::string& path) const {
        try {
            if(h_==INVALID_HANDLE_VALUE)return false;
            const auto w=platform::to_wide(path);
            HANDLE check=CreateFileW(w.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
            if(check==INVALID_HANDLE_VALUE)return false;
            BY_HANDLE_FILE_INFORMATION a{},b{};
            const bool ok=GetFileInformationByHandle(h_,&a)&&GetFileInformationByHandle(check,&b)&&
                a.dwVolumeSerialNumber==b.dwVolumeSerialNumber&&a.nFileIndexHigh==b.nFileIndexHigh&&
                a.nFileIndexLow==b.nFileIndexLow&&a.nFileSizeHigh==b.nFileSizeHigh&&a.nFileSizeLow==b.nFileSizeLow;
            CloseHandle(check);return ok;
        } catch(...) {return false;}
    }
    bool same_fd(int fd) const {
        if(h_==INVALID_HANDLE_VALUE||fd<0)return false;
        const auto raw=_get_osfhandle(fd);
        if(raw==-1)return false;
        HANDLE check=reinterpret_cast<HANDLE>(raw);
        BY_HANDLE_FILE_INFORMATION a{},b{};
        return GetFileInformationByHandle(h_,&a)&&GetFileInformationByHandle(check,&b)&&
            a.dwVolumeSerialNumber==b.dwVolumeSerialNumber&&a.nFileIndexHigh==b.nFileIndexHigh&&
            a.nFileIndexLow==b.nFileIndexLow&&a.nFileSizeHigh==b.nFileSizeHigh&&a.nFileSizeLow==b.nFileSizeLow;
    }
    bool open_profile(const std::string& path,size_t expected,std::string_view digest) {
        try {
            const auto w=platform::to_wide(path);
            h_=CreateFileW(w.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
            if(h_==INVALID_HANDLE_VALUE)return false;
            LARGE_INTEGER size{};
            if(!GetFileSizeEx(h_,&size)||size.QuadPart!=(LONGLONG)expected || !expected || expected>262144)return false;
            std::string bytes(expected,'\0');DWORD got=0;
            return ReadFile(h_,bytes.data(),(DWORD)bytes.size(),&got,nullptr)&&got==bytes.size()&&
                sha256_hex(bytes)==digest;
        } catch(...) {return false;}
    }
    bool open(const std::string& path) {
        try {
            const auto w=platform::to_wide(path);
            h_=CreateFileW(w.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
            if(h_==INVALID_HANDLE_VALUE)return false;
            LARGE_INTEGER sz{};
            if(!GetFileSizeEx(h_,&sz)||sz.QuadPart!=(LONGLONG)pack_bytes)return false;
            for(size_t i=0;i<part_count;++i){
                LARGE_INTEGER off{};off.QuadPart=(LONGLONG)parts[i].offset;
                if(!SetFilePointerEx(h_,off,nullptr,FILE_BEGIN))return false;
                std::string bytes((size_t)parts[i].size,'\0');DWORD got=0;
                if(!ReadFile(h_,bytes.data(),(DWORD)bytes.size(),&got,nullptr)||got!=bytes.size()||
                   !match(i,bytes.data(),bytes.size()))return false;
            }
            return true;
        } catch(...) {return false;}
    }
};
#else
// The approved scoped profile is Windows-only. Never fall back to weak identity.
class PackPin {
public:
    PackPin()=default;PackPin(const PackPin&)=delete;PackPin& operator=(const PackPin&)=delete;
    bool same(const std::string&) const{return false;}
    bool same_fd(int) const{return false;}
    bool open_profile(const std::string&,size_t,std::string_view){return false;}
    bool open(const std::string&){return false;}
};
#endif
class RamScope {
    uint64_t previous_=0;bool entered_=false;
public:
    bool enter(){previous_=platform::ram_reserve();if(previous_>host_floor)return false;
        platform::set_ram_reserve(host_floor);entered_=true;return platform::ram_reserve()==host_floor;}
    ~RamScope(){if(entered_)platform::set_ram_reserve(previous_);}
};
inline bool live_memory(uint64_t card,uint64_t host_need=0,uint64_t gpu_need=0) {
    platform::HostMemory h;
    if(!platform::host_available_memory(h))return false;
    return rooms(h.physical_available,h.commit_available,card,host_need,gpu_need);
}
inline bool ready_floor(uint64_t card) {
    platform::HostMemory h;
    return platform::host_available_memory(h)&&h.physical_available>=host_floor&&
        h.commit_available!=~uint64_t{0}&&h.commit_available>=host_floor&&card>=card_floor;
}
}
