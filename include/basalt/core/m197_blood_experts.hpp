#pragma once
// M197: the experts.layout Blood plan across the thinnest ABI (blood_m193.dll), consumed by the
// stock gemma4 / mistral5 pack loaders under BLOOD_M197_BLOOD_EXPERTS=1. The pure Blood m189
// experts parse (m189_parse_experts_layout, mirrored from gemma4/pack.cpp) does the work; C only
// loads the DLL, calls it and consumes the flat schedule - it does not re-implement the parse.
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core::m197 {

/// True when BLOOD_M197_BLOOD_EXPERTS=1. Default off keeps the stock C++ parse unchanged.
bool blood_experts_enabled();

/// Run the Blood experts.layout plan over `text` with the geometry's `n_layers` authoritative (the
/// stock loaders size p.experts by it and require every layer). Fills the per-layer schedule in
/// layer order - gu/dt (int64), off/by (uint64) - plus n_expert/total from the section header.
/// False + err on a missing DLL or a Blood plan error (bad line / missing layer / duplicate layer /
/// out of range); the caller fails closed, with no fallback to its own parse.
bool blood_experts_plan(const std::string& text, int64_t n_layers, std::vector<int64_t>& gu,
                        std::vector<int64_t>& dt, std::vector<uint64_t>& off, std::vector<uint64_t>& by,
                        uint64_t& n_expert, uint64_t& total, std::string& err);

/// How many times the Blood plan has run - proof that it, not the stock C++ parse, did the work.
uint64_t call_count();

}  // namespace basalt::core::m197