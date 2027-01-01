// M322 v2: bounded ordered consumer-mark sweep. No pointer or physical index
// crosses the ABI, and only the stock-observed prefix is consumed.
#pragma once
#include <cstdint>

namespace basalt::core::m322 {
constexpr uint64_t kMaxEntries=64;
constexpr uint64_t kNone=~uint64_t{0};
enum class Status { Ok, Disabled, Unsupported, DllFail, ThreadFail, Trap, BloodErr, BadPlan, Exc };
Status last_status();
struct ConsumerMarkPlan {
    bool ok=false;
    uint64_t code=0,count=0,first_pending_entry=kNone,failed=0,processed=0,ready_mask=0;
};
// Pure stock decision on the already acquired snapshot. Inactive/tail
// state values are not observed; stop at the first active failure.
inline ConsumerMarkPlan stock_mark(uint64_t n,const uint64_t* state,const uint64_t* reading) {
    ConsumerMarkPlan p;
    if(n>kMaxEntries||(n&&(!state||!reading)))return p;
    for(uint64_t i=0;i<n;i++){
        if(reading[i]>1)return {};
        p.processed=i+1;
        if(!reading[i])continue;
        switch(state[i]){
            case 0:if(p.first_pending_entry==kNone)p.first_pending_entry=i;break;
            case 1:++p.count;p.ready_mask|=uint64_t{1}<<i;break;
            case 2:p.failed=1;p.ok=true;return p;
            default:return {};
        }
    }
    p.ok=true;
    return p;
}
// The Blood plan must equal the exact stock-observed prefix/mark arithmetic.
// Runtime/compile opt-in both required; result reset on error.
bool filereads_consumer_plan(uint64_t n,const uint64_t* state,const uint64_t* reading,ConsumerMarkPlan& p);
bool blood_enabled();
uint64_t m322_calls();
}
