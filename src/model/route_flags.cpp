// src/model/route_flags.cpp - see basalt/model/route_flags.hpp.
#include "basalt/model/route_flags.hpp"
#include "sol_model_config.hpp"

#include "basalt/log.hpp"
#include "basalt/model/flag_table.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/program/options.hpp"

#include <cstdio>
#include <cstdlib>

namespace basalt::model {
namespace {
constexpr int kRouteTailSkipMaxK = 16;   // the most routed experts per token of any model's router
}  // namespace

void read_route_flag(Flag flag, FlagArgs& args, RouteFlags& r, int& code) {
    if (flag == Flag::route_tail_skip) {
        r.tail_skip = RouteFlags::kTailSkipBare;
        bool has = false;
        long v = 0;
        if (const char* word = args.peek()) {
            char* e = nullptr;
            v = std::strtol(word,&e,10);
            has = e != word && *e == '\0';
            if (has) args.take();
        }
#ifdef BLOOD_SOL_MODEL_CONFIG
        if (sol_cfg::enabled()) {
            const std::array<uint64_t,4> in{sol_cfg::RouteRead,0,(uint64_t) has,(uint64_t) (int64_t) v};
            std::array<uint64_t,1> out{};
            if (sol_cfg::run(in,out) == sol_cfg::Status::Ok) {
                const auto result = std::bit_cast<int64_t>(out[0]);
                if (result == RouteFlags::kTailSkipBare || (result >= 1 && result < kRouteTailSkipMaxK)) {
                    r.tail_skip = (int) result;
                    sol_cfg::consumed(sol_cfg::RouteRead);
                    return;
                }
            }
        }
#endif
        if (has) {
            if (v < 1 || v >= kRouteTailSkipMaxK) {
                basalt::log::error("basalt", "--route-tail-skip: R must be 1..k-1 (k: the model's routed experts per token)");
                code = 2;
                return;
            }
            r.tail_skip = (int) v;
        }
    } else if (flag == Flag::route_prior) {
        r.prior = RouteFlags::kPriorBare;
        bool has = false;
        float v = 0;
        if (const char* word = args.peek()) {
            char* e = nullptr;
            v = std::strtof(word,&e);
            has = e != word && *e == '\0';
            if (has) args.take();
        }
#ifdef BLOOD_SOL_MODEL_CONFIG
        if (sol_cfg::enabled()) {
            const std::array<uint64_t,4> in{sol_cfg::RouteRead,1,(uint64_t) has,std::bit_cast<uint32_t>(v)};
            std::array<uint64_t,1> out{};
            if (sol_cfg::run(in,out) == sol_cfg::Status::Ok && out[0] <= UINT32_MAX) {
                const float result = std::bit_cast<float>((uint32_t) out[0]);
                if (result == RouteFlags::kPriorBare || (result > 0.0f && result <= 16.0f)) {
                    r.prior = result;
                    sol_cfg::consumed(sol_cfg::RouteRead);
                    return;
                }
            }
        }
#endif
        if (has) {
            if (!(v > 0.0f && v <= 16.0f)) {
                basalt::log::error("basalt", "--route-prior: LAMBDA must be in (0, 16]");
                code = 2;
                return;
            }
            r.prior = v;
        }
    }
}

std::optional<int> finish_route_flags(program::CommonOptions& o, int top_k, float prior_bare, const char* area) {
    RouteFlags& r = o.route;
    uint64_t effects = 0;
    bool planned = false;
#ifdef BLOOD_SOL_MODEL_CONFIG
    if (sol_cfg::enabled()) {
        const std::array<uint64_t,5> in{sol_cfg::RouteFinish,(uint64_t) (int64_t) r.tail_skip,
            std::bit_cast<uint32_t>(r.prior),(uint64_t) (int64_t) top_k,std::bit_cast<uint32_t>(prior_bare)};
        std::array<uint64_t,3> out{};
        if (sol_cfg::run(in,out) == sol_cfg::Status::Ok && out[1] <= UINT32_MAX && out[2] <= 3) {
            const int64_t t = std::bit_cast<int64_t>(out[0]);
            if (t >= INT32_MIN && t <= INT32_MAX) {
                const float prior = std::bit_cast<float>((uint32_t) out[1]);
                r.tail_skip = (int) t; r.prior = prior; effects = out[2];
                planned = true;
                sol_cfg::consumed(sol_cfg::RouteFinish);
            }
        }
    }
#endif
    if (!planned) {
        if (r.prior == RouteFlags::kPriorBare) r.prior = prior_bare;
        if (r.tail_skip != 0) {
            if (top_k < 2) {
                basalt::log::error(area, "--route-tail-skip needs the model's routed experts per token");
                return 2;
            }
            if (r.tail_skip == RouteFlags::kTailSkipBare) r.tail_skip = top_k - 1;
            if (r.tail_skip >= top_k) {
                basalt::log::error(area, "--route-tail-skip: R must be 1..%d (the model routes %d experts per token)", top_k - 1, top_k);
                return 2;
            }
        }
        effects = (r.prior > 0.0f ? 1u : 0u) | (r.tail_skip > 0 ? 2u : 0u);
    }
    char effect[128];
    if (effects & 1u) {
        std::snprintf(effect, sizeof effect, "--route-prior %g changes expert routing", (double) r.prior);
        o.lossy.push_back({"--route-prior", effect});
    }
    if (effects & 2u) {
        std::snprintf(effect, sizeof effect, "--route-tail-skip %d drops low-ranked missed experts", r.tail_skip);
        o.lossy.push_back({"--route-tail-skip", effect});
    }
    return std::nullopt;
}

}  // namespace basalt::model
