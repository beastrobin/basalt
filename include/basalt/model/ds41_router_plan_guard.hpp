#pragma once
// The exact scoped DS41 router planner's bounded read contract. No filesystem,
// CUDA or model allocation here. The owner supplies a same-open-file verifier.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace basalt::model {
inline constexpr uint64_t kDs41RouterCount=40;
inline constexpr uint64_t kDs41RouterBytes=7864320; // 5120 * 384 * F32
inline constexpr uint64_t kDs41RouterChunk=256*1024;
inline constexpr uint64_t kDs41RouterBudget=kDs41RouterCount*kDs41RouterBytes;
struct Ds41RouterRange {
    std::string name;
    int type=0;
    uint64_t offset=0,bytes=0;
    std::vector<uint64_t> shape;
};
class Ds41RouterReadGuard {
    struct Row {uint64_t off=0,bytes=0;bool seen=false;};
    std::array<Row,kDs41RouterCount> rows_{};
    uint64_t section_off_,section_bytes_,read_=0,cursor_=0,admitted_=0,calls_=0;
    int fd_=-1,active_=-1;
    bool installed_=false,failed_=false;
    std::function<bool(int)> same_fd_;
    bool verify_fd(int fd) const noexcept { try{return same_fd_&&same_fd_(fd);}catch(...){return false;} }
public:
    Ds41RouterReadGuard(uint64_t section_off,uint64_t section_bytes,std::function<bool(int)> identity)
        :section_off_(section_off),section_bytes_(section_bytes),same_fd_(std::move(identity)) {}
    Ds41RouterReadGuard(const Ds41RouterReadGuard&)=delete;
    Ds41RouterReadGuard& operator=(const Ds41RouterReadGuard&)=delete;
    bool fail(){failed_=true;return false;}
    bool claim_call(){
        if(calls_!=0||failed_){calls_=2;return fail();}
        calls_=1;return true;
    }
    bool declare(uint64_t sec_off,uint64_t sec_bytes,const std::vector<Ds41RouterRange>& ranges){
        if(failed_||calls_!=1||installed_||sec_off!=section_off_||sec_bytes!=section_bytes_||
           sec_off>std::numeric_limits<uint64_t>::max()-sec_bytes||ranges.size()!=kDs41RouterCount)return fail();
        std::array<bool,kDs41RouterCount> occupied{};
        for(const auto& r:ranges){
            size_t id=kDs41RouterCount;
            for(size_t i=0;i<kDs41RouterCount;++i)if(r.name=="blk."+std::to_string(i)+".ffn_gate_inp.weight"){id=i;break;}
            const bool shape=r.shape.size()==2&&((r.shape[0]==5120&&r.shape[1]==384)||(r.shape[0]==384&&r.shape[1]==5120));
            if(id==kDs41RouterCount||occupied[id]||r.type!=0||r.bytes!=kDs41RouterBytes||!shape||
               r.offset<sec_off||r.offset-sec_off>sec_bytes||r.bytes>sec_bytes-(r.offset-sec_off))return fail();
            occupied[id]=true;rows_[id]={r.offset,r.bytes,false};
        }
        for(size_t i=0;i<rows_.size();++i)for(size_t j=0;j<i;++j)
            if(rows_[i].off<rows_[j].off+rows_[j].bytes&&rows_[j].off<rows_[i].off+rows_[i].bytes)return fail();
        installed_=true;return true;
    }
    bool open_fd(int fd){
        if(failed_||!installed_||fd<0||fd_>=0||!verify_fd(fd))return fail();
        fd_=fd;return true;
    }
    bool begin_router(std::string_view name,uint64_t off,uint64_t bytes,int fd){
        if(failed_||!installed_||fd_<0||fd!=fd_||active_>=0||!verify_fd(fd))return fail();
        size_t id=kDs41RouterCount;
        for(size_t i=0;i<rows_.size();++i)if(name=="blk."+std::to_string(i)+".ffn_gate_inp.weight"){id=i;break;}
        if(id==kDs41RouterCount||rows_[id].seen||rows_[id].off!=off||rows_[id].bytes!=bytes)return fail();
        active_=(int)id;cursor_=0;return true;
    }
    // Debit conservatively BEFORE actual pread_all. Its chunks fill at most n,
    // including internal partial-read retries; errors are never refunded.
    bool debit(int fd,uint64_t off,uint64_t n){
        if(failed_||active_<0||fd!=fd_)return fail();
        const Row& r=rows_[(size_t)active_];
        if(cursor_>=r.bytes||off!=r.off+cursor_||
           n!=std::min(kDs41RouterChunk,r.bytes-cursor_)||n>kDs41RouterBudget-read_)return fail();
        read_+=n;cursor_+=n;return true;
    }
    bool finish_router(){
        if(failed_||active_<0||cursor_==0)return fail();
        rows_[(size_t)active_].seen=true;++admitted_;active_=-1;cursor_=0;return true;
    }
    bool complete() const {
        return !failed_&&calls_==1&&installed_&&fd_>=0&&active_<0&&admitted_==kDs41RouterCount&&
            read_>=kDs41RouterCount*kDs41RouterChunk&&read_<=kDs41RouterBudget;
    }
    uint64_t calls() const{return calls_;}
    uint64_t admitted() const{return admitted_;}
    uint64_t requested_bytes() const{return read_;}
};
// Original stock F32 low-half probe, with optional exact read authorization.
// Production passes platform::pread_all; independent CPU tests pass a bounded
// synthetic callback. Null guard retains original behavior for all stock callers.
template<class Read> bool ds41_f32_probe(int fd,uint64_t off,uint64_t bytes,bool& exact,std::string& err,
                                         Ds41RouterReadGuard* guard,Read&& read) {
    exact=false;
    if(fd<0||bytes==0||(bytes%4)!=0){
        if(guard){guard->fail();err="invalid bounded router range";return false;}
        return true;
    }
    std::vector<uint32_t> buf(kDs41RouterChunk/sizeof(uint32_t));
    uint64_t done=0;
    while(done<bytes){
        const size_t want=(size_t)std::min(kDs41RouterChunk,bytes-done);
        if(guard&&!guard->debit(fd,off+done,want)){err="bounded router read refused";return false;}
        if(!read(fd,buf.data(),want,off+done)){
            if(guard)guard->fail();
            err="failed to read F32 tensor while verifying BF16 representation";return false;
        }
        const size_t n=want/sizeof(uint32_t);
        size_t i=0;
        for(;i+1<n;i+=2){
            uint64_t pair=0;std::memcpy(&pair,&buf[i],sizeof(pair));
            if((pair&0x0000FFFF0000FFFFull)!=0)return true;
        }
        if(i<n&&(buf[i]&0xFFFFu)!=0)return true;
        done+=want;
    }
    exact=true;return true;
}
}
