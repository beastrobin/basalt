#include "basalt/core/m317_blood_vocab_unspell.hpp"
#include "../program/tokenizer/bpe_byte_alphabet.hpp"
#include <atomic>
#include <cstdlib>
#include <algorithm>
#include <limits>
namespace basalt::core::m317 {
namespace {
using namespace tokenizer_blood;
constexpr uint64_t kEntryCap=2000000,marker=31703;
std::atomic<uint64_t> consumed_calls{0};
thread_local Status status=Status::Disabled;
bool fail(Status s){status=s;return false;}
bool valid_ty(uint64_t v){return v<=127||v>=UINT64_MAX-127;}
}
std::uint64_t m317_calls(){return consumed_calls.load(std::memory_order_relaxed);}
Status last_status(){return status;}
void mark_consumed(Result& r){
    if(r.ok&&!r.consumed){r.consumed=true;consumed_calls.fetch_add(1,std::memory_order_relaxed);}
}
bool blood_enabled(){
#if defined(BLOOD_M317_VOCAB_UNSPELL) && BLOOD_M317_VOCAB_UNSPELL
    const char* e=std::getenv("BLOOD_M317_VOCAB_UNSPELL");
    return e&&e[0]=='1'&&e[1]=='\0';
#else
    return false;
#endif
}
bool vocab_unspell_plan(const std::string& text,const std::vector<EntryIn>& entries,Result& r){
    r={};
    if(!blood_enabled())return fail(Status::Disabled);
#if defined(_WIN32) && defined(BLOOD_M317_VOCAB_UNSPELL) && BLOOD_M317_VOCAB_UNSPELL
    using namespace tokenizer_blood;
    if(entries.size()>kEntryCap)return fail(Status::Unsupported);
    size_t total=0;uint64_t maxid=UINT64_MAX;
    for(const auto& v:entries){
        if(v.key_off!=total||v.key_len>text.size()-total||v.id>INT32_MAX||!valid_ty(v.ty))
            return fail(Status::Unsupported);
        total+=size_t(v.key_len);
        maxid=maxid==UINT64_MAX?v.id:std::max(maxid,v.id);
    }
    if(total!=text.size())return fail(Status::Unsupported);
    size_t rows=0,ib=0,ni=0,rb=0,rawcap=0,no=0;
    if(!mul(entries.size(),32,rows)||!add(16,rows,ib)||!add(ib,total,ni)||
       !add(32,rows,rb)||!mul(total,4,rawcap)||!add(rawcap,64,rawcap)||!add(rb,rawcap,no))
        return fail(Status::Unsupported);
    try{
        std::vector<uint8_t> in(ni),out(no);
        wr(in.data(),0,entries.size());wr(in.data(),8,text.size());
        for(size_t i=0;i<entries.size();++i){const auto& v=entries[i];const auto b=16+i*32;
            wr(in.data(),b,v.key_off);wr(in.data(),b+8,v.key_len);wr(in.data(),b+16,v.id);wr(in.data(),b+24,v.ty);}
        if(total)std::memcpy(in.data()+ib,text.data(),total);
        static const auto api=load("m317_vocab_unspell_v2");
        const auto st=invoke(api,in.data(),in.size(),out.data(),out.size());
        if(st!=Status::Ok)return fail(st);
        if(rd(out.data(),0)!=0||rd(out.data(),8)!=entries.size()||rd(out.data(),16)!=maxid||rd(out.data(),24)!=marker)
            return fail(Status::BadPlan);
        // Exact stock raw bytes and classifications; all offsets validated
        // before forming any result ranges or allocating the consumer table.
        using namespace basalt::program::byte_spell;
        const auto& alpha=byte_alphabet();
        size_t used=0;std::string expected;
        for(size_t i=0;i<entries.size();++i){
            const auto& v=entries[i];const auto b=32+i*32;
            const auto off=rd(out.data(),b),len=rd(out.data(),b+8),pure=rd(out.data(),b+16),special=rd(out.data(),b+24);
            if(off!=used||len>rawcap-used||pure>1||special>1)return fail(Status::BadPlan);
            const std::string_view key(text.data()+size_t(v.key_off),size_t(v.key_len));
            const bool want_special=v.ty==3||v.ty==4;
            bool want_pure;
            if(want_special){want_pure=is_pure_byte_alphabet(key,alpha);expected.assign(key);}
            else want_pure=unspell(key,expected,alpha);
            if(pure!=uint64_t(want_pure)||special!=uint64_t(want_special)||len!=expected.size()||
               (len&&std::memcmp(out.data()+rb+used,expected.data(),size_t(len))!=0))
                return fail(Status::BadPlan);
            used+=size_t(len);
        }
        Result valid;valid.ok=true;valid.n_entries=entries.size();valid.max_id=maxid;valid.entries.reserve(entries.size());
        for(size_t i=0;i<entries.size();++i){const auto b=32+i*32;
            const size_t off=size_t(rd(out.data(),b)),len=size_t(rd(out.data(),b+8));
            EntryPlan p;p.pure=rd(out.data(),b+16);p.special=rd(out.data(),b+24);
            p.raw.assign(out.data()+rb+off,out.data()+rb+off+len);valid.entries.push_back(std::move(p));}
        r=std::move(valid);status=Status::Ok;return true;
    }catch(...){return fail(Status::Exc);}
#else
    (void)text;(void)entries;return fail(Status::DllFail);
#endif
}
}
