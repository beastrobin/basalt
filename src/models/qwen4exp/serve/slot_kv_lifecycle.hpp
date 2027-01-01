#pragma once
// Owner-side shared lifecycle driver: actual Engine uses these exact helpers.
// No host adapter may mutate model resources from the Blood call.
#include "basalt/core/sol_slot_kv.hpp"
#include <string>
#include <vector>

namespace basalt::models::qwen4exp::serve::slot_kv_lifecycle {
using namespace basalt::core::sol_slot_kv;
inline void cancel_pending(std::vector<int64_t>& due,int b){
    if((size_t)b<due.size())due[(size_t)b]=-1;
}
inline bool defer_or_clear(std::vector<int64_t>& due,int b,int64_t pos,bool loan){
    if(trim(b>=0,loan).action==Action::Defer){
        if(due.size()<=(size_t)b)due.resize((size_t)b+1,-1);
        due[(size_t)b]=pos;
        return true;
    }
    cancel_pending(due,b);
    return false;
}
template<class Apply>
void apply_due(std::vector<int64_t>& pending,bool loan,Apply&& apply){
    if(loan && due(true,false).action==Action::Wait)return;
    for(size_t b=0;b<pending.size();++b){
        if(due(false,pending[b]>=0).action!=Action::Apply)continue;
        const int64_t pos=pending[b];
        pending[b]=-1; // clear before executing possibly reentrant owner trim
        apply((int)b,pos);
    }
}
template<class Sides,class Poisoned,class Release>
bool rollback_sides(const Sides& before,int b,std::string& why,bool refused,Poisoned&& poisoned,Release&& release){
    for(size_t j=before.size();j>0;--j){
        const auto& side=before[j-1];
        if(!side.state)continue;
        const bool bad=poisoned(*side.state);
        const auto p=rollback(bad,side.cells,b>0);
        if(p.action==Action::Invalid){refused=false;why+=" (invalid slot rollback state)";continue;}
        std::string re;
        if(!release((int)(j-1),*side.state,p.action==Action::ReleaseUnknown?-1:int64_t(p.value),re,p.action==Action::ReleaseForced)&&!bad){
            refused=false;
            why+=" (slot rollback failed: "+re+")";
        }
    }
    return refused;
}
}
