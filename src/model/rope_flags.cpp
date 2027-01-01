// src/model/rope_flags.cpp - see basalt/model/rope_flags.hpp.
#include "basalt/model/rope_flags.hpp"
#include "sol_model_config.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/log.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace basalt::model {

#ifdef BLOOD_SOL_MODEL_CONFIG
namespace {
uint64_t type_code(const std::string& s) {
    if (s.empty()) return 0;
    if (s=="none") return 1;
    if (s=="linear") return 2;
    if (s=="yarn") return 3;
    return 4;
}
std::array<uint64_t,8> flag_bits(const RopeFlags& r) {
    return {std::bit_cast<uint64_t>(r.scale),std::bit_cast<uint64_t>(r.freq_base),
            std::bit_cast<uint64_t>(r.freq_scale),std::bit_cast<uint64_t>(r.orig_ctx),
            std::bit_cast<uint64_t>(r.ext_factor),std::bit_cast<uint64_t>(r.attn_factor),
            std::bit_cast<uint64_t>(r.beta_fast),std::bit_cast<uint64_t>(r.beta_slow)};
}
std::array<uint64_t,8> config_bits(const kernels::RopeScaling& c) {
    return {std::bit_cast<uint64_t>(c.freq_base),std::bit_cast<uint64_t>(c.factor),
            std::bit_cast<uint64_t>(c.freq_scale_in),std::bit_cast<uint64_t>(c.orig_ctx),
            std::bit_cast<uint64_t>(c.ext_factor),std::bit_cast<uint64_t>(c.attn_factor),
            std::bit_cast<uint64_t>(c.beta_fast),std::bit_cast<uint64_t>(c.beta_slow)};
}
template<size_t N>
void pack(std::array<uint64_t,N>& dst,size_t at,const std::array<uint64_t,8>& bits) {
    for(size_t i=0;i<bits.size();++i) dst[at+i]=bits[i];
}
bool blood_resolve(const RopeFlags& f,const RopeKeys& k,kernels::RopeScaling& c,bool& note) {
    if (!sol_cfg::enabled()) return false;
    using RST=kernels::RopeScalingType;
    std::array<uint64_t,31> in{sol_cfg::RopeResolve,type_code(f.type),type_code(k.type),(uint64_t)c.type};
    pack(in,4,flag_bits(f));
    in[12]=std::bit_cast<uint64_t>(k.factor);in[13]=std::bit_cast<uint64_t>(k.orig_ctx);
    in[14]=std::bit_cast<uint64_t>(k.freq_base);
    pack(in,15,config_bits(c));pack(in,23,config_bits(kernels::RopeScaling{}));
    std::array<uint64_t,10> out{};
    if(sol_cfg::run(in,out)!=sol_cfg::Status::Ok || out[0]>2 || out[1]>1)return false;
    c.type=(RST)out[0];note=out[1]!=0;
    c.freq_base=std::bit_cast<double>(out[2]);c.factor=std::bit_cast<double>(out[3]);
    c.freq_scale_in=std::bit_cast<double>(out[4]);c.orig_ctx=std::bit_cast<double>(out[5]);
    c.ext_factor=std::bit_cast<double>(out[6]);c.attn_factor=std::bit_cast<double>(out[7]);
    c.beta_fast=std::bit_cast<double>(out[8]);c.beta_slow=std::bit_cast<double>(out[9]);
    return true;
}
}
#endif

std::string rope_flag_words(const RopeFlags& r) {
    const RopeFlags d;
    bool used = false, planned = false;
#ifdef BLOOD_SOL_MODEL_CONFIG
    if (sol_cfg::enabled()) {
        std::array<uint64_t,18> in{sol_cfg::RopeWords,type_code(r.type)};
        pack(in,2,flag_bits(r));pack(in,10,flag_bits(d));
        std::array<uint64_t,1> out{};
        if (sol_cfg::run(in,out)==sol_cfg::Status::Ok && out[0]<=1) {
            used=out[0]!=0;planned=true;sol_cfg::consumed(sol_cfg::RopeWords);
        }
    }
#endif
    if (!planned)
        used = !(r.type.empty() && r.scale == d.scale && r.freq_base == d.freq_base && r.freq_scale == d.freq_scale &&
                 r.orig_ctx == d.orig_ctx && r.ext_factor == d.ext_factor && r.attn_factor == d.attn_factor &&
                 r.beta_fast == d.beta_fast && r.beta_slow == d.beta_slow);
    if (!used) return {};
    char num[256];
    std::snprintf(num, sizeof num, " %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g", r.scale, r.freq_base, r.freq_scale, r.orig_ctx,
                  r.ext_factor, r.attn_factor, r.beta_fast, r.beta_slow);
    return "rope " + r.type + num;
}

// Only the ranges: the configuration is resolved once the model file has had its say.  Anything invalid stops the
// start here rather than becoming a NaN angle in a rotation.
std::optional<int> check_rope_flags(const RopeFlags& r, const char* area) {
#ifdef BLOOD_SOL_MODEL_CONFIG
    if (sol_cfg::enabled()) {
        std::array<uint64_t,10> in{sol_cfg::RopeCheck,type_code(r.type)};
        pack(in,2,flag_bits(r));
        std::array<uint64_t,1> out{};
        if (sol_cfg::run(in,out)==sol_cfg::Status::Ok && out[0]==1) {
            sol_cfg::consumed(sol_cfg::RopeCheck);
            return std::nullopt;
        }
    }
#endif
    if (!r.type.empty() && r.type != "none" && r.type != "linear" && r.type != "yarn") {
        basalt::log::error(area, "--rope-scaling must be none, linear or yarn (got '%s')", r.type.c_str());
        return 2;
    }
    // every knob FINITE first: a NaN passes every range comparison below
    for (const double v : {r.scale, r.freq_base, r.freq_scale, r.orig_ctx, r.ext_factor, r.attn_factor, r.beta_fast, r.beta_slow})
        if (!std::isfinite(v)) {
            basalt::log::error(area, "a rope scaling knob is not a finite number (%g)", v);
            return 2;
        }
    // 0 is the absent default; an explicit factor must extend, not shrink
    if (r.scale != 0 && r.scale < 1.0) {
        basalt::log::error(area, "--rope-scale %g must be >= 1 (it extends the context, not shrinks it)", r.scale);
        return 2;
    }
    if (r.freq_base != 0 && r.freq_base <= 1.0) {
        basalt::log::error(area, "--rope-freq-base must be a base above 1 (0 = the model's)");
        return 2;
    }
    if (r.freq_scale < 0 || r.orig_ctx < 0 || r.ext_factor < -1.0 || r.attn_factor <= 0 || r.beta_fast <= 0 || r.beta_slow <= 0) {
        basalt::log::error(area, "invalid rope scaling knob (see usage: --yarn-ext-factor <0 = auto, "
                                 "--yarn-orig-ctx 0 = default, the rest positive)");
        return 2;
    }
    return std::nullopt;
}

RopeKeys rope_keys(const GgufFile& g, const std::string& arch) {
    RopeKeys k;
    if (const MetaValue* v = g.get(arch + ".rope.freq_base")) k.freq_base = v->num();
    if (const MetaValue* v = g.get(arch + ".rope.scaling.type")) k.type = v->s;
    if (const MetaValue* v = g.get(arch + ".rope.scaling.factor")) k.factor = v->num();
    if (const MetaValue* v = g.get(arch + ".rope.scaling.original_context_length")) k.orig_ctx = v->num();
    return k;
}

bool resolve_rope_scaling(const RopeFlags& f, const RopeKeys& k, int64_t max_context, const char* area,
                          kernels::RopeScaling& out, std::string& err) {
    using RST = kernels::RopeScalingType;
    kernels::RopeScaling c = out;
    bool note = false, planned = false;
#ifdef BLOOD_SOL_MODEL_CONFIG
    planned = blood_resolve(f,k,c,note);
#endif
    if (!planned) {
        if (!f.type.empty()) {
            // check_rope_flags pinned the spelling; `none` here is the flag opting OUT of the model file's keys
            c.type = f.type == "linear" ? RST::Linear : f.type == "yarn" ? RST::YaRN : RST::None;
        } else if (!k.type.empty()) {
            if (k.type == "linear") c.type = RST::Linear;
            else if (k.type == "yarn") c.type = RST::YaRN;
            else if (k.type != "none") {
                err = "the model file carries rope.scaling.type '" + k.type + "' - none, linear or yarn only";
                return false;
            }
        }
        if (f.scale > 0) c.factor = f.scale;   // an explicit factor, 1 included
        else if (k.factor > 1.0) c.factor = k.factor;
        if (f.freq_base > 0) c.freq_base = f.freq_base;
        else if (k.freq_base > 1.0) c.freq_base = k.freq_base;
        if (f.orig_ctx > 0) c.orig_ctx = f.orig_ctx;
        else if (k.orig_ctx >= 1) c.orig_ctx = k.orig_ctx;
        c.freq_scale_in = f.freq_scale;
        c.ext_factor = f.ext_factor >= 0 ? f.ext_factor : (c.type == RST::YaRN ? 1.0 : 0.0);
        c.attn_factor = f.attn_factor;
        c.beta_fast = f.beta_fast;
        c.beta_slow = f.beta_slow;
        if (c.type == RST::None) {
            // none is the trained rotation, exactly: the scaling knobs are inert, and resetting them keeps the logged
            // config honest.  Only the frequency base and the trained context survive: they are the model's, not knobs.
            const bool knobs = f.scale > 1.0 || f.freq_scale > 0 || f.ext_factor > 0 || f.attn_factor != 1.0;
            const double base = c.freq_base, orig = c.orig_ctx;
            c = kernels::RopeScaling{};
            c.freq_base = base;
            c.orig_ctx = orig;
            note = knobs;
        }
    }
    if (note)
        basalt::log::info(area, "note: no rope scaling is active (none), so --rope-scale, --rope-freq-scale and the "
                                "--yarn-* knobs have no effect");
    // the resolved config as a whole, with the one rule every rotation site also applies: the ranges cannot see a model
    // file value, nor a combination such as a --rope-freq-scale that turns the resolved factor non-finite
    if (const char* why = kernels::rope_scaling_invalid(c)) {
        char buf[384];
        std::snprintf(buf, sizeof buf, "invalid rope scaling configuration: %s (type %s, factor %g, freq_scale %g, base %g, "
                      "original context %g)", why, c.type == RST::YaRN ? "yarn" : c.type == RST::Linear ? "linear" : "none",
                      c.factor, c.freq_scale(), c.freq_base, c.orig_ctx);
        err = buf;
        return false;
    }
#ifdef BLOOD_SOL_MODEL_CONFIG
    // Retain the one kernel-side validity rule (including float32 round-trip
    // and magnitude correction), so invalid resolved states never commit.
    if (planned) sol_cfg::consumed(sol_cfg::RopeResolve);
#endif
    out = c;
    if (c.type == RST::None) return true;
    basalt::log::info(area, "rope scaling %s, factor %.6g (freq_scale %.6g, base %.6g, mscale %.6f), --max-context %lld "
                            "against a trained context of %.0f", c.type == RST::YaRN ? "yarn" : "linear", c.factor,
                      c.freq_scale(), c.freq_base, c.mscale(), (long long) max_context, c.orig_ctx);
    if ((double) max_context <= c.orig_ctx)
        basalt::log::info(area, "note: the context is within the trained %.0f - no position needs the extension, and the "
                                "resolved scaling still applies to every angle", c.orig_ctx);
    // only when there IS a magnitude correction: YaRN's log term (ext_factor != 0) or an explicit --yarn-attn-factor
    if (c.mscale() != 1.0)
        basalt::log::info(area, "note: the %s magnitude correction scales cos and sin by %.6f at every position",
                          c.type == RST::YaRN ? "YaRN" : "--yarn-attn-factor", c.mscale());
    return true;
}

}  // namespace basalt::model
