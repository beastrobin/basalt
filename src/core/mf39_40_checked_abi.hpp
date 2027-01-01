#pragma once
// Shared, bounded MF39/MF40 host-only foreign ABI guard. No device operations.
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <array>
#include <mutex>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif
namespace basalt::core::detail {
inline bool add(uint64_t a,uint64_t b,uint64_t& r){if(a>UINT64_MAX-b)return false;r=a+b;return true;}
inline bool mul(uint64_t a,uint64_t b,uint64_t& r){if(b && a>UINT64_MAX/b)return false;r=a*b;return true;}
#ifdef _WIN32
template<class Status> class MfCheckedAbi {
    using Fn=uint64_t(*)(const uint8_t*,size_t,uint8_t*,size_t,uint8_t*,size_t);
    using Enter=int32_t(*)(); using Leave=void(*)(); using Trap=int32_t(*)();
    struct Abi { Fn fn{}; Enter enter{}; Leave leave{}; Trap trap{},cdtrap{}; } abi_;
    std::once_flag once_;
    const char* symbol_;
    void load(){
        const HMODULE h=LoadLibraryA("blood_m193.dll");
        if(!h)return;
        Abi a{reinterpret_cast<Fn>(GetProcAddress(h,symbol_)),
              reinterpret_cast<Enter>(GetProcAddress(h,"blood_thread_enter")),
              reinterpret_cast<Leave>(GetProcAddress(h,"blood_thread_leave")),
              reinterpret_cast<Trap>(GetProcAddress(h,"blood_last_trap_code")),
              reinterpret_cast<Trap>(GetProcAddress(h,"blood_cdylib_last_trap"))};
        if(a.fn && a.enter && a.leave && a.trap && a.cdtrap) abi_=a;
        else FreeLibrary(h);
    }
    struct Registration { Leave leave; ~Registration(){leave();} };
public:
    explicit MfCheckedAbi(const char* symbol):symbol_(symbol){}
    Status run(const uint8_t* in,size_t n,uint8_t* out,size_t len,const uint64_t (&expected)[4]) {
        if(!in || !out || !n || !len || len>sizeof(expected) || len%8)return Status::Truncated;
        try { std::call_once(once_,[this]{load();}); } catch(...) {return Status::DllFail;}
        if(!abi_.fn)return Status::DllFail;
        // Complement every byte of every expected output word, including fields
        // that the current scalar wrapper will not read. No/partial writes cannot
        // accidentally be accepted as a legitimate zero or valid smaller buffer.
        const auto* bytes=reinterpret_cast<const uint8_t*>(expected);
        for(size_t i=0;i<len;++i)out[i]=uint8_t(~bytes[i]);
        std::array<uint8_t,512> err{};
        try {
            if(abi_.enter()!=0)return Status::ThreadFail;
            Registration registration{abi_.leave};
            const auto rc=abi_.fn(in,n,out,len,err.data(),err.size());
            const auto trap=abi_.trap(), cdtrap=abi_.cdtrap();
            if(trap || cdtrap)return Status::Trap;
            if(rc==2)return Status::Unsupported;
            if(rc)return Status::BloodErr;
            // No textual error marker is interpreted and err is never read as
            // an unbounded C string; both typed traps and rc must be clean.
            if(std::memcmp(out,expected,len)!=0)return Status::InvalidOutput;
        } catch(...) {return Status::Exc;}
        return Status::Ok;
    }
};
#endif
}
