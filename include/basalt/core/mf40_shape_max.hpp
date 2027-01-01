#pragma once
// MF40 caller-side scratch planning: SWA/full layers can have different heads,
// key/value counts and widths. Capture actual layer shapes once and dispatch
// the q and k maxima using their own winner, not the first layer (or each other).
#include "basalt/core/mf40_gemma4_session_batch_adapter_planning.hpp"
#include <cstdint>

namespace basalt::core::mf40 {
struct WidthShape { int64_t n_head=0, hd=0, n_kv=0; };
struct SharedWidths { int64_t qmax=0, kmax=0; };
template<class Shape,class QDispatch,class KDispatch,class Status>
SharedWidths shared_widths(int layers,Shape&& shape,bool enabled,QDispatch&& qdispatch,KDispatch&& kdispatch,Status&& status) {
    SharedWidths widths;
    WidthShape qshape,kshape;
    for(int l=0;l<layers;++l) {
        const auto sh=shape(l);
        const int64_t q=(int64_t)sh.n_head*sh.hd, k=(int64_t)sh.n_kv*sh.hd;
        if(q>widths.qmax){widths.qmax=q;qshape={sh.n_head,sh.hd,sh.n_kv};}
        if(k>widths.kmax){widths.kmax=k;kshape={sh.n_head,sh.hd,sh.n_kv};}
    }
    // Only actual winning layer shapes are ever sent. The native caller
    // retains the exact stock max on typed failure or malformed output; each
    // field consumes its status before any other call can overwrite it.
    if(enabled && widths.qmax>0 && qshape.n_head>0 && qshape.hd>0 && qshape.n_kv>=0){
        const auto q=qdispatch((uint64_t)qshape.n_head,(uint64_t)qshape.hd,(uint64_t)qshape.n_kv);
        if(status()==Mf40Status::Ok && q==(uint64_t)widths.qmax) widths.qmax=(int64_t)q;
    }
    if(enabled && widths.kmax>0 && kshape.n_head>=0 && kshape.hd>0 && kshape.n_kv>0){
        const auto k=kdispatch((uint64_t)kshape.n_head,(uint64_t)kshape.hd,(uint64_t)kshape.n_kv);
        if(status()==Mf40Status::Ok && k==(uint64_t)widths.kmax) widths.kmax=(int64_t)k;
    }
    return widths;
}
} // namespace basalt::core::mf40
