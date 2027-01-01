#pragma once
#include <cstdint>
#include <string_view>

namespace basalt::bridge::glm_chat {
inline constexpr uint64_t GiB=1ull<<30;
inline constexpr int context=2048, output_cap=256, experts=7200;
inline constexpr uint64_t resident=48*GiB, ram_floor=64*GiB, host_start=128*GiB, card_start=90*GiB;
inline constexpr int vram_mib=16384;
enum class Mode { Off, Bounded, Invalid };
inline Mode mode(std::string_view arch,const char* flag) {
    if(arch!="glm5next" && arch!="glm5-next") return Mode::Off;
    if(!flag || std::string_view(flag)=="0") return Mode::Off;
    return std::string_view(flag)=="1"?Mode::Bounded:Mode::Invalid;
}
inline bool exact_cache(const char* s) {return s && std::string_view(s)=="7200";}
inline bool allowed(int64_t ctx,int64_t output,int cache,bool draft,bool adaptive,
                    int batch,int tb,int shared,uint64_t host,uint64_t free_card,int64_t declared_context) {
    return ctx==context && output==output_cap && cache==experts && !draft && !adaptive &&
           batch==1 && tb==1 && shared==0 && host>=host_start && free_card>=card_start &&
           declared_context>=context;
}
template<class Options> inline void options(Options& o) {
    o.resident_budget=resident;o.resident_budget_given=true;
    o.vram_reserve_mib=vram_mib;o.vram_reserve_given=true;
    o.ram_reserve_mib=int64_t(ram_floor>>20);
}
template<class Options,class Load> inline bool bind(const Options& o,Load& l) {
    if(o.max_context!=context || o.max_new!=output_cap || o.expert_cache!=experts ||
       o.spec!=0 || !o.spec_given || !o.greedy || o.kv!="fp16" || o.batch!=1 || o.serve ||
       o.gpus.mode!=decltype(o.gpus.mode)::One || o.gpus.cards.size()!=1 || o.gpus.cards[0].device!=0 ||
       o.resident_budget!=resident || !o.resident_budget_given ||
       o.vram_reserve_mib!=vram_mib || !o.vram_reserve_given ||
       o.ram_reserve_mib!=int64_t(ram_floor>>20) ||
       l.max_context!=context || l.sessions!=1 || l.expert_cache!=experts ||
       l.spec!=0 || l.draft || l.kv!="fp16" || l.gpus.mode!=decltype(l.gpus.mode)::One ||
       l.gpus.cards.size()!=1 || l.gpus.cards[0].device!=0 || l.prompt_cache_every!=0) return false;
    l.resident_budget=o.resident_budget;
    l.vram_reserve_mib=o.vram_reserve_mib;l.vram_reserve_given=o.vram_reserve_given;
    return true;
}
// The GLM model has no context() override: the successfully allocated session owns
// both the logical window and physical cache extent. Refuse incomplete/mismatched owners.
template<class Session> inline bool allocated_context(Session& s) {
    const auto& cache=s.caches();
    return s.context()==uint64_t(context) && s.n_seq()==1 &&
           cache.context()==s.context() && cache.n_seq()==s.n_seq() &&
           !cache.empty() && cache.bytes()>0;
}
// Lifetime brackets actual adapter start, all session work and teardown;
// scoped to one native worker and restores process-local stock setting on exit.
class RamScope {
    using Get=uint64_t(*)();using Set=void(*)(uint64_t);
    Set set_=nullptr;uint64_t old_=0;
public:
    RamScope()=default;
    RamScope(const RamScope&)=delete;RamScope& operator=(const RamScope&)=delete;
    bool enter(Get get,Set set) {
        old_=get();if(old_>ram_floor)return false;set_=set;set_(ram_floor);
        return get()==ram_floor;
    }
    ~RamScope(){if(set_)set_(old_);}
};
}
