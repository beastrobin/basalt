// Host-only decisions used directly by Dflash2Drafter::commit and commit_window.
// No CUDA types, launches, allocation, or session-data reads.
#pragma once
#include "basalt/core/m296_blood_dflash2_commit.hpp"
#include <algorithm>
#include <climits>

namespace basalt::core::m296 {
inline bool valid_lane_session(int lane,int sess,size_t sessions) {
    return lane>=0 && lane<=1 && sess>=0 && (size_t)sess<sessions;
}
inline bool valid_rows(int row,int n,int cap) {
    return row>=0 && n>=0 && row<=cap && n<=cap-row;
}
inline CommitPlanM stock_commit(int lane,int sess,int row,int n,int64_t pos,int rows,bool has_rings,
                                int scratch,int sessions,int64_t at,int stages,int64_t from,int64_t srows) {
    CommitPlanM p; p.ok=true;p.ring_at_next=(uint64_t)at;p.from_next=(uint64_t)from;
    if(n<=0)return p;
    if(!valid_lane_session(lane,sess,(size_t)std::max(sessions,0))||!valid_rows(row,n,rows)){
        p.error=1;return p;
    }
    if(!has_rings){p.error=2;return p;}
    if(lane==1&&scratch>0&&n>scratch){p.split=1;p.step=(uint64_t)scratch;p.n_sub=(uint64_t)(1+(n-1)/scratch);}
    else p.n_sub=1;
    if(stages<=0||srows<=0||srows>INT64_MAX/stages||at<0){p.error=1;return p;}
    const int64_t capacity=srows*stages;
    if(!p.split&&n>capacity){p.error=1;return p;}
    p.ring_at_next=(uint64_t)(at>capacity-n ? n : at+n);
    p.from_next=(uint64_t)std::min(from,pos);
    return p;
}
template<class Native> CommitPlanM commit_host(int lane,int sess,int row,int n,int64_t pos,int rows,bool has_rings,
                      int scratch,int sessions,int64_t at,int stages,int64_t from,int64_t srows, Native&& native) {
    auto p=native(lane,sess,row,n,pos,rows,has_rings,scratch,sessions,at,stages,from,srows);
    if(p.ok)return p;
    return stock_commit(lane,sess,row,n,pos,rows,has_rings,scratch,sessions,at,stages,from,srows);
}
inline int stock_kv_per(int layers,int ktap,int kv,int T) {
    const int t=std::max(T,1);return std::max(1,std::min({layers,ktap/t,kv/t}));
}
template<class Native> int kv_per(int layers,int ktap,int kv,int T,Native&& native) {
    const auto p=native(layers,ktap,kv,T);
    return p.ok&&p.per>0&&p.per<=INT_MAX ? (int)p.per:stock_kv_per(layers,ktap,kv,T);
}
// The row and session guards are interleaved as in stock; error 4 is the C++ missing-rings error.
// For zero total rows, stock returns success before checking the segment cap or row order.
template<class HasRings,class Native> CommitWindowM window_host(const int* session,const int* row,const int* n,int count,
                        size_t sessions,int cap,int segs,HasRings&& has_rings,Native&& native) {
    CommitWindowM p;p.ok=true;
    if(count<=0)return p;
    if(!session||!row||!n){p.error=1;return p;}
    for(int i=0;i<count;++i){
        if(!valid_lane_session(0,session[i],sessions)||!valid_rows(row[i],n[i],cap)){p.error=1;return p;}
        if(!has_rings(session[i])){p.error=4;return p;}
        p.T=std::max(p.T,(uint64_t)(row[i]+n[i]));
    }
    if(p.T==0)return p;
    // Do not pass more than the ABI's 64 array entries. Preserve stock's preceding validation.
    if(count>64||count>segs||row[0]!=0){p.error=2;return p;}
    auto b=native(count,(int)std::min<size_t>(sessions,INT_MAX),segs,cap,row[0],row,n);
    if(b.ok)return b;
    for(int i=0;i+1<count;++i)if(row[i+1]<=row[i]){p.error=3;return p;}
    return p;
}
}