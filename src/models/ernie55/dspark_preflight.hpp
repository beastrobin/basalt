#pragma once
// Host metadata invariants shared by the actual pack parser and DSpark loader.
#include "models/ernie55/pack.hpp"
#include "basalt/core/mf60_61_host_checks.hpp"

namespace basalt::models::ernie55 {
inline constexpr int kDsparkBF16 = 30;  // GGUF type id

inline bool dspark_target_layers_valid(const Geometry& g, const DsparkPack& dp, std::string& err) {
    uint64_t count = 0;
    if (g.n_layers <= 0 || g.n_embd <= 0 ||
        !core::mf6061::feature_floats(dp.target_layers.size(), uint64_t(g.n_embd), count) || !count) {
        err = "invalid dspark feature count";
        return false;
    }
    for (int layer : dp.target_layers) {
        if (layer < 0 || layer >= g.n_layers) {
            err = "meta.dspark target_layer out of range";
            return false;
        }
    }
    // Preserve the original order: feature_slot indexes that order. Sorting
    // the actual vector would silently change the projection columns.
    auto sorted = dp.target_layers;
    std::sort(sorted.begin(), sorted.end());
    if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
        err = "meta.dspark duplicate target_layer";
        return false;
    }
    return true;
}

inline bool dspark_markov_extent(int rank, int vocab, uint64_t& elements, uint64_t& bytes) {
    return rank > 0 && vocab > 0 &&
        core::mf6061::mul(uint64_t(rank), uint64_t(vocab), elements) &&
        core::mf6061::mul(elements, sizeof(uint16_t), bytes) &&
        bytes <= SIZE_MAX && elements <= std::vector<uint16_t>().max_size();
}

inline bool dspark_markov_valid(const Geometry& g, const DsparkPack& dp, std::string& err) {
    const auto* t = dp.find("markov_w1.weight");
    uint64_t elements = 0, bytes = 0, host = 0;
    if (!t) {
        err = "missing dspark markov_w1.weight";
        return false;
    }
    if (!dspark_markov_extent(dp.markov_rank, g.n_vocab, elements, bytes) ||
        t->type != kDsparkBF16 || t->shape.size() != 2 ||
        t->shape[0] != uint64_t(dp.markov_rank) || t->shape[1] != uint64_t(g.n_vocab) ||
        t->bytes != bytes || !core::mf6061::host_bytes(elements, dp.experts_bytes, host)) {
        err = "invalid dspark markov_w1.weight shape/type/extent";
        return false;
    }
    return true;
}
} // namespace basalt::models::ernie55
