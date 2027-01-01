#pragma once
// MF39 caller-side capture: the host predicates are lazy, some inspect CUDA
// state / update routing observations. Capture only what stock would evaluate.
#include "basalt/core/mf39_mistral5_work_layout_batch_scratch_prompt_routing.hpp"

namespace basalt::core::mf39 {
struct RoutedPayCapture { bool fits=false, proceed=false; };
template<class Fits>
RoutedPayCapture capture_routed_pay(int rows,int max_rows,bool acts,Fits&& fits) {
    RoutedPayCapture c;
    if (rows>=1 && rows<=max_rows && acts) c.fits=fits();
    c.proceed=rows>=1 && rows<=max_rows && acts && c.fits;
    return c;
}
struct TakeOpenCapture {
    bool pass_serves=false, chunk_by_chunk=false, routed_pays=false, pass=false, routed=false;
    bool take() const { return routed || pass; }
};
template<class Serves,class Chunk,class Pays>
TakeOpenCapture capture_take_open(bool staging,bool small,int boundary,Serves&& serves,Chunk&& chunk,Pays&& pays) {
    TakeOpenCapture c;
    // Keep stock left-to-right short-circuit: no pass planner for no staging,
    // small staging or an existing boundary; never judge a routed read unless
    // that chunk-by-chunk route is actually admitted.
    c.pass=!staging || (!small && (boundary>=0 || (c.pass_serves=serves())));
    c.routed=staging && (c.chunk_by_chunk=chunk(c.pass)) && (c.routed_pays=pays());
    return c;
}
template<class Dispatch,class Status>
bool consume_predicate(bool enabled,bool stock,Dispatch&& dispatch,Status&& status) {
    if (enabled) {
        const auto v=dispatch();
        if (status()==Mf39Status::Ok && v==(uint64_t)stock) return v!=0;
    }
    return stock;
}
} // namespace basalt::core::mf39
