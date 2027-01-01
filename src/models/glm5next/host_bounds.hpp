#pragma once
// Checked host geometry and allocation extents. GPU ownership remains in GlmForward.
#include "models/glm5next/pack.hpp"
#include "basalt/core/mf67_69_glm_host.hpp"
#include <initializer_list>
#include <cmath>
#include <limits>
namespace basalt::models::glm5next::host_bounds {
namespace gh=basalt::core::mf67_69;
inline bool extent(std::initializer_list<uint64_t> factors,uint64_t& o){
    o=1;for(auto f:factors)if(!gh::mul(o,f,o))return false;return o<=SIZE_MAX;
}
inline bool json_uint(const core::Json& j,uint64_t max,uint64_t& out){
    if(j.type==core::Json::Type::Int){if(j.neg&&j.u)return false;if(j.u>max)return false;out=j.u;return true;}
    if(j.type!=core::Json::Type::Float||!std::isfinite(j.f)||j.f<0||std::floor(j.f)!=j.f||
       j.f>=std::ldexp(1.0,64)||j.f>double(max))return false;
    const auto v=uint64_t(j.f);if(v>max)return false;out=v;return true;
}
inline bool json_float(const core::Json& j,float& out){
    if(!j.is_number())return false;
    const double v=j.num();
    if(!std::isfinite(v)||std::abs(v)>std::numeric_limits<float>::max())return false;
    out=float(v);return true;
}
struct Plan{
    int D=0,sh=0,wider=0,n_sel=0,n_top=0;
    uint64_t pools=0,conv_bytes=0,first_bytes=0,first_floats=0;
};
inline bool selection(const Geometry& g,uint64_t context,int& top,int& stride){
    if(!context||context>gh::imax||g.kpool<=0||g.idx_top_k<=0)return false;
    const uint64_t kp=uint64_t(g.kpool),pool=context/kp;
    const uint64_t t=std::max<uint64_t>(1,std::min(pool,uint64_t(g.idx_top_k)/kp));
    uint64_t n=0;
    if(!gh::mul(kp,t,n)||!gh::add(n,kp-1,n)||n>gh::imax-63)return false;
    top=int(t);stride=int(n);return true;
}
inline bool geometry(const Geometry& g,uint64_t context,uint64_t cache_context,Plan& p){
    p={};
    if(g.n_layers<=0||g.nextn<0||g.nextn>1||g.nextn>=g.n_layers||
        g.leading_dense<0||g.leading_dense>g.n_model_layers()||
        g.kinds.size()!=size_t(g.n_layers)||g.n_embd<=0||g.n_vocab<=0||g.n_head<=0||
        g.kda_head_dim<=0||g.conv<2||g.qk_dim<=0||g.v_dim<=0||g.q_lora<=0||g.kv_lora<=0||
        g.idx_heads<=0||g.idx_dim<=0||g.idx_top_k<=0||g.kpool<=0||g.n_expert<=0||
        g.n_used<=0||g.n_used>8||g.n_used>g.n_expert||g.n_ff_exp<=0||g.n_ff<0||
        (g.leading_dense>0&&g.n_ff==0)||g.n_shared<0||g.n_ff_shexp<0||
        !context||context>gh::imax||!cache_context||cache_context>gh::imax)return false;
    uint64_t d=0,sh=0,hv=0,x=0;
    // These exact Blood/stock checked widths drive the forward allocations below.
    if(!gh::scalar(gh::Op::SharedWidth,d,uint64_t(g.n_head),uint64_t(g.kda_head_dim))||
       !gh::scalar(gh::Op::SharedWidth,sh,uint64_t(g.shared_ffn()),uint64_t(g.n_shared))||
       !gh::scalar(gh::Op::SharedWidth,hv,uint64_t(g.n_head),uint64_t(g.v_dim)))return false;
    // Other host/kernel widths are int expressions, not widened allocation sizes.
    for(auto n:{uint64_t(g.qk_dim),uint64_t(g.kv_lora)})
        if(!extent({uint64_t(g.n_head),n},x)||x>gh::imax)return false;
    if(!extent({uint64_t(g.idx_heads),uint64_t(g.idx_dim)},x)||x>gh::imax||
       !extent({3,d},x)||x>gh::imax||!extent({4,uint64_t(g.n_embd)},x)||x>gh::imax||
       !selection(g,context,p.n_top,p.n_sel))return false;
    p.D=int(d);p.sh=int(sh);p.wider=std::max(g.kv_lora,int(hv));p.pools=cache_context/uint64_t(g.kpool);
    uint64_t nkda=0,nmla=0;
    for(int l=0;l<g.n_layers;++l){
        if(g.kinds[size_t(l)]!=0&&g.kinds[size_t(l)]!=1)return false;
        if(l<g.n_model_layers()){if(g.is_mla(l))++nmla;else ++nkda;}
    }
    uint64_t state=0,conv=0;
    if(!extent({d,uint64_t(g.kda_head_dim)},state)||!extent({3,d,uint64_t(g.conv-1)},conv)||
       !gh::add(state,conv,p.first_floats)||
       !extent({nkda,p.first_floats,sizeof(float)},p.first_bytes)||
       !extent({nkda,3,uint64_t(g.conv),d,sizeof(float)},p.conv_bytes))return false;
    // Even if no KDA layer exists, these independently used row/byte extents must fit.
    if(!extent({p.first_floats,sizeof(float)},x)||
       !extent({uint64_t(g.conv),d,sizeof(float)},x))return false;
    // Check the basic one-sequence backing extents at the declared geometry, not just the forward window.
    uint64_t total=0;
    auto add_bytes=[&](std::initializer_list<uint64_t> fs){
        uint64_t b=0;return extent(fs,b)&&gh::add(total,b,total)&&total<=SIZE_MAX;
    };
    if(!add_bytes({nkda,p.first_floats,4})||!add_bytes({nmla+uint64_t(g.nextn),cache_context,uint64_t(g.kv_lora),4})||
       !add_bytes({nmla,std::max<uint64_t>(1,p.pools),uint64_t(g.idx_dim),4})||
       !add_bytes({nmla,uint64_t(g.kpool-1),uint64_t(g.idx_dim),2,4}))return false;
    return true;
}
inline bool window(const Geometry& g,uint64_t context,uint64_t cache_context,int tokens,Plan& p){
    if(tokens<=0||!geometry(g,context,cache_context,p))return false;
    const uint64_t T=tokens,E=g.n_embd,D=p.D,H=g.n_head,HD=g.kda_head_dim,KV=g.kv_lora,
        KP=g.kpool,IDD=g.idx_dim,wide=std::max(g.n_ff,g.n_ff_exp),sh=p.sh,
        nsel=p.n_sel,ntop=p.n_top,pools=p.pools,R=std::min(tokens,256);
    // Bound every host-derived allocation term before freeing the previous scratch set.
    // Accumulate 4-byte units, including conservatively counting the optional drafter rows.
    uint64_t sum=0;
    auto units=[&](std::initializer_list<uint64_t> fs){
        uint64_t n=0;return extent(fs,n)&&n<=SIZE_MAX/4&&gh::add(sum,n,sum)&&sum<=SIZE_MAX/4;
    };
    return units({T,E,19}) && units({T,24,2}) && units({T,200}) && units({T,4}) &&
        units({T,D,7}) && units({T,HD,2}) && units({T,H}) && units({D,4}) && units({H}) &&
        units({T,uint64_t(g.q_lora),2}) && units({T,KV,2}) && units({T,H,uint64_t(g.qk_dim)}) &&
        units({T,IDD,3}) && units({T,uint64_t(g.idx_heads),IDD}) && units({T,uint64_t(g.idx_heads)}) &&
        units({T,H,KV,2}) && units({T,H,uint64_t(std::max(g.qk_dim,g.kv_lora))}) &&
        units({T,uint64_t(std::max(g.kv_lora,g.v_dim))}) && units({T,uint64_t(p.wider)}) &&
        units({uint64_t(g.conv-1)+R,3,D}) && units({R,4*D+2*H}) &&
        units({T/KP+2,KP,IDD,2}) && units({uint64_t(std::min(tokens,64)),H,(nsel+63)/64,514}) &&
        units({T,wide,3}) && units({T,sh,3}) && units({T,uint64_t(g.n_expert)}) &&
        units({T,uint64_t(g.n_used),2}) && units({T,pools}) && units({T,ntop}) &&
        units({T,nsel}) && units({T,3}) && units({KP,pools}) &&
        units({uint64_t(std::max(1,g.kpool-1)),T}) &&
        // Conservative prompt scratch (row and gate buffers plus padded q8 activations).
        // The existing PromptMoe owner separately checks its own concrete size plan.
        units({T,uint64_t(g.n_used),E}) && units({T,uint64_t(g.n_used),3}) &&
        units({T,uint64_t(g.n_ff_exp),3}) && units({T+128,2*((E+511)/512*512)+
            ((uint64_t(g.n_ff_exp)+511)/512*512)}) && units({128});
}
}
