#pragma once
// Metadata-only ERNIE planner pin. Fixed approved format cohort; no payload
// range, user-supplied file range, full-file digest, or real load authorization.
#include "basalt/core/flashnext_profile.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/platform/file.hpp"
#include <array>
#include <string>
#include <string_view>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#endif
namespace basalt::models::ernie55::metadata_plan {
struct PinPart { uint64_t offset,bytes; std::string_view digest; };
inline constexpr uint64_t pin_pack_bytes=166719235602ull;
inline constexpr std::array<PinPart,3> pin_parts{{
    {0,65536,"10b7b88f5afb3ad6f6dd3c8edc427e52e0c58597ef6073b5dedfc00bc5f18f02"},
    {166713098240ull,6137362,"e4ccdb2187e30831024a8adfd887fdb111bb759551c370d3fb0379a65f45e15e"},
    {143763963904ull,1297,"cba0c79e9ff427881c796a5d923b0ced47a5135b084b4515c77a5d5107f30035"}
}};
inline constexpr uint64_t pin_budget=6204195;
inline constexpr PinPart pin_rank{0,172052,"bb9367143ed6927f9924ff7bf387b36e55cf1e1f5f58482746406a4cfc2b20c7"};
// Actual caller passes the immutable three-part profile above. The helper
// checks/digests in order: never query a named region before the header matches.
template<size_t N,class Read> bool verify_pin_parts(const std::array<PinPart,N>& parts,uint64_t file_bytes,uint64_t budget,Read read){
    try{
        uint64_t used=0;
        for(const auto& p:parts){
            if(!p.bytes||p.bytes>16ull*1024*1024||p.offset>file_bytes||p.bytes>file_bytes-p.offset||
               used>budget||p.bytes>budget-used||p.digest.size()!=64)return false;
            used+=p.bytes;
            std::string bytes;
            if(!read(p.offset,p.bytes,bytes)||bytes.size()!=p.bytes||basalt::flash_profile::sha256_hex(bytes)!=p.digest)return false;
        }
        return used==budget;
    }catch(...){return false;}
}
class MetadataPin {
#ifdef _WIN32
    HANDLE h_=INVALID_HANDLE_VALUE;
    uint64_t bytes_=0;
    std::string path_;
    BY_HANDLE_FILE_INFORMATION identity_{};
    static bool file_info(HANDLE h,BY_HANDLE_FILE_INFORMATION& i){
        return h!=INVALID_HANDLE_VALUE&&h!=nullptr&&GetFileType(h)==FILE_TYPE_DISK&&GetFileInformationByHandle(h,&i)&&
          !(i.dwFileAttributes&(FILE_ATTRIBUTE_DIRECTORY|FILE_ATTRIBUTE_REPARSE_POINT|FILE_ATTRIBUTE_OFFLINE|0x40000u|0x400000u));
    }
    static uint64_t size(const BY_HANDLE_FILE_INFORMATION& i){return (uint64_t(i.nFileSizeHigh)<<32)|i.nFileSizeLow;}
    static bool local_path(const std::string& p){
        if(p.size()<3||!((p[0]>='a'&&p[0]<='z')||(p[0]>='A'&&p[0]<='Z'))||p[1]!=':'||(p[2]!='/'&&p[2]!=char(92)))return false;
        wchar_t drive[]={wchar_t(p[0]),L':',wchar_t(92),0};
        return GetDriveTypeW(drive)==DRIVE_FIXED;
    }
    bool identity(HANDLE h)const{
        BY_HANDLE_FILE_INFORMATION i{};
        return file_info(h,i)&&size(i)==bytes_&&i.dwVolumeSerialNumber==identity_.dwVolumeSerialNumber&&
            i.nFileIndexHigh==identity_.nFileIndexHigh&&i.nFileIndexLow==identity_.nFileIndexLow&&
            i.ftLastWriteTime.dwHighDateTime==identity_.ftLastWriteTime.dwHighDateTime&&
            i.ftLastWriteTime.dwLowDateTime==identity_.ftLastWriteTime.dwLowDateTime;
    }
    void reset(){if(h_!=INVALID_HANDLE_VALUE){CloseHandle(h_);h_=INVALID_HANDLE_VALUE;}bytes_=0;path_.clear();identity_={};}
    bool open_exact(const std::string& path,uint64_t expected){
        if(h_!=INVALID_HANDLE_VALUE||!local_path(path))return false;
        const auto w=platform::to_wide_path(path);
        h_=CreateFileW(w.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,
                      FILE_ATTRIBUTE_NORMAL|FILE_FLAG_OPEN_REPARSE_POINT,nullptr);
        if(!file_info(h_,identity_)||size(identity_)!=expected){reset();return false;}
        bytes_=expected;path_=path;return true;
    }
    bool read_at(uint64_t off,uint64_t n,std::string& out){
        if(!identity(h_)||off>bytes_||n>bytes_-off||!n||n>16ull*1024*1024)return false;
        LARGE_INTEGER pos{},got_pos{};pos.QuadPart=(LONGLONG)off;DWORD got=0;
        if(!SetFilePointerEx(h_,pos,&got_pos,FILE_BEGIN)||got_pos.QuadPart!=pos.QuadPart)return false;
        out.assign((size_t)n,char(0));
        return ReadFile(h_,out.data(),(DWORD)n,&got,nullptr)&&got==n&&identity(h_);
    }
#endif
public:
    MetadataPin()=default;MetadataPin(const MetadataPin&)=delete;MetadataPin& operator=(const MetadataPin&)=delete;
    ~MetadataPin(){
#ifdef _WIN32
        reset();
#endif
    }
    bool open_pack(const std::string& path){
#ifdef _WIN32
        try{
            if(!open_exact(path,pin_pack_bytes))return false;
            if(verify_pin_parts(pin_parts,pin_pack_bytes,pin_budget,[&](uint64_t o,uint64_t n,std::string& b){return read_at(o,n,b);})&&same(path))return true;
            reset();return false;
        }catch(...){reset();return false;}
#else
        (void)path;return false;
#endif
    }
    bool open_profile(const std::string& path){
#ifdef _WIN32
        try{
            if(!open_exact(path,pin_rank.bytes))return false;
            if(verify_pin_parts(std::array<PinPart,1>{pin_rank},pin_rank.bytes,pin_rank.bytes,[&](uint64_t o,uint64_t n,std::string& b){return read_at(o,n,b);})&&same(path))return true;
            reset();return false;
        }catch(...){reset();return false;}
#else
        (void)path;return false;
#endif
    }
    bool same(const std::string& path)const{
#ifdef _WIN32
        try{
            if(h_==INVALID_HANDLE_VALUE||path_!=path||!identity(h_))return false;
            const auto w=platform::to_wide_path(path);
            HANDLE other=CreateFileW(w.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,
                                     FILE_ATTRIBUTE_NORMAL|FILE_FLAG_OPEN_REPARSE_POINT,nullptr);
            if(other==INVALID_HANDLE_VALUE)return false;
            const bool ok=identity(other);CloseHandle(other);return ok;
        }catch(...){return false;}
#else
        (void)path;return false;
#endif
    }
    bool same_fd(int fd)const{
#ifdef _WIN32
        if(fd<0||!identity(h_))return false;
        const auto raw=_get_osfhandle(fd);
        return raw!=-1&&identity(reinterpret_cast<HANDLE>(raw));
#else
        (void)fd;return false;
#endif
    }
    bool same_file(const core::ModelFile& file)const{
#ifdef _WIN32
        const auto f=file.file();
        return f&&file.path()==path_&&file.pack_bytes()==bytes_&&same_fd(f->fd());
#else
        (void)file;return false;
#endif
    }
};
// Explicit process-lifetime lock of the standalone one-plan CLI. Default
// engine/bridge routes never open it. No private path/volume/file ID in source.
inline MetadataPin process_pin;
}
