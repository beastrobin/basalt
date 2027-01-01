#pragma once
#include <array>
#include <cstdint>
#include <limits>

// The single-device Mistral5 ensure/trim owner's policy snapshots. No device,
// pool or session handles cross this ABI. Actual side effects remain in the
// native owner, which takes a fresh snapshot after each attempted operation.
namespace basalt::core::mf_mistral_kv {
enum class Phase:uint64_t { Reserve, FailedBack, HostResult, IdleResult, Tier, LendSize, FullLend, Trim, TrimChoice, HostFit, PoolFit };
enum class Act:uint64_t { Back, PoolRefuse, Error, ReclaimHost, ReclaimIdle, Retry, HostRefuse, ReleaseCopies, Tier,
    DropPrompt, Shrink, PartialLend, LendAll, Refuse, LendBytes, KeepLoan, NoTrim, KeepIdle, Trim };
constexpr uint64_t kVersion=1,kMarker=7101001;
using Input=std::array<uint64_t,12>;
using Output=std::array<uint64_t,9>;
enum : unsigned { Attempt=2, Keep=3, Lent=4, Shrunk=5, A=6,B=7,C=8,D=9,E=10,F=11 };
enum : unsigned { Action=2, NextAttempt=3, NextKeep=4, NextLent=5, NextShrunk=6, Bytes=7, Aux=8 };
inline bool bit(uint64_t x){return x<=1;}
inline bool add(uint64_t a,uint64_t b,uint64_t& x){if(a>UINT64_MAX-b)return false;x=a+b;return true;}
inline bool stock(const Input& i,Output& o) {
    if(i[0]!=kVersion || i[1]>uint64_t(Phase::PoolFit) || i[Attempt]>3 || !bit(i[Keep]) ||
        !bit(i[Lent]) || !bit(i[Shrunk]))return false;
    if((i[Attempt]==0 && (i[Lent]||i[Shrunk])) ||
       (i[Attempt]==1 && (i[Lent]||!i[Shrunk])) ||
       (i[Attempt]>=2 && (!i[Lent]||!i[Shrunk])))return false;
    const auto a=i[A],b=i[B],c=i[C],d=i[D],e=i[E],f=i[F];
    o={kVersion,kMarker,0,i[Attempt],i[Keep],i[Lent],i[Shrunk],0,0};
    auto act=[&](Act x){o[Action]=uint64_t(x);};
    auto drop=[&]{act(Act::DropPrompt);o[NextKeep]=0;};
    auto full=[&]{act(Act::LendAll);o[NextLent]=1;o[NextAttempt]=3;};
    switch(Phase(i[1])){
    case Phase::Reserve: { // floor, room, copies, mapped_ext, frozen, partial/no homes
        if(!bit(e)||!bit(f)||d>INT64_MAX)return false;
        const uint64_t ext=!e&&!f?d:0;
        const auto rem=b>c?b-c:0;
        const auto extra=i[Keep]&&rem>ext?rem-ext:0;
        if(!add(a,extra,o[Bytes]))return false;
        o[Aux]=ext;act(Act::Back);break;
    }
    case Phase::FailedBack: // pool_short, usable, host_oom (queried only if usable/no pool short)
        if(!bit(a)||!bit(b)||!bit(c)||d||e||f||(a&&(b||c))||(!b&&c))return false;
        act(a?Act::PoolRefuse:!b?Act::Error:c?Act::ReclaimHost:Act::ReclaimIdle);break;
    case Phase::HostResult: // reclaim result
        if(!bit(a)||b||c||d||e||f)return false;
        act(a?Act::Retry:Act::HostRefuse);break;
    case Phase::IdleResult: // reclaim result, copy bytes (not queried if reclaimed)
        if(!bit(a)||c||d||e||f||(a&&b))return false;
        act(a?Act::Retry:b?Act::ReleaseCopies:Act::Tier);break;
    case Phase::Tier: // has_homes, shrinkable_ext, prompt_room, frozen, partial_lend
        if(!bit(a)||!bit(d)||!bit(e)||f)return false;
        if(a&&b&&i[Keep]&&c>b){drop();break;}
        if(!d&&i[Attempt]==0){act(Act::Shrink);o[NextAttempt]=1;o[NextShrunk]=1;break;}
        if(!d&&!a&&i[Attempt]==1&&e){act(Act::PartialLend);o[NextAttempt]=2;o[NextLent]=1;break;}
        if(!d&&!a&&i[Attempt]<=2){full();break;}
        if(i[Keep]&&c){drop();break;}
        act(Act::Refuse);break;
    case Phase::LendSize: // growth, room
        if(i[Attempt]!=1||c||d||e||f||!add(a,i[Keep]?b:0,o[Bytes]))return false;
        act(Act::LendBytes);break;
    case Phase::FullLend:
        if(i[Attempt]<1||i[Attempt]>2||a||b||c||d||e||f)return false;
        full();break;
    case Phase::Trim: // nonnegative clamped positions, backed, valid, loan
        if(a>INT64_MAX||b>INT64_MAX||c>INT64_MAX||!bit(d)||e||f)return false;
        o[Bytes]=a<c?a:c;  // next cells_valid
        if(d)act(Act::KeepLoan);
        else if(a>=b)act(Act::NoTrim);
        else act(Act::Trim);
        break;
    case Phase::TrimChoice: // positions, slots, usable, loan; sampled after synchronization
        if(a>INT64_MAX||b>INT32_MAX||!bit(c)||!bit(d)||e||f)return false;
        act(a==0&&b>1&&c&&!d?Act::KeepIdle:Act::Trim);break;
    case Phase::HostFit: // required RAM, available, budget-known
        if(!bit(c)||d||e||f)return false;
        act(!a||!c||a<=b?Act::Retry:Act::ReclaimHost);break;
    case Phase::PoolFit: // required bytes, free bytes, sampled under pool mutex
        if(c||d||e||f)return false;
        act(a<=b?Act::Retry:Act::PoolRefuse);break;
    }
    return true;
}
bool enabled();
bool blood(const Input&,const Output&,Output&);
uint64_t calls();
inline bool plan(const Input& i,Output& o){
    Output expected{};
    if(!stock(i,expected))return false; // invalid arithmetic/shape cannot reach owner side effects
    if(enabled()&&blood(i,expected,o))return true;
    o=expected;return true;
}
inline Act action(const Output& o){return Act(o[Action]);}
}
