// src/models/inkling2/caches.hpp - one visit's caches in a session: its keys and values (a ring of the window and a
// window's rows for a sliding-window visit, a cell per position for a full-attention one) and the rings of its short
// convolutions' inputs.
#pragma once

#include "basalt/models/inkling2/kernels.hpp"
#include "basalt/core/mf10_inkling2_session.hpp"

#include <algorithm>
#include <cstdint>

namespace basalt::models::inkling2 {

/// The cells of a visit's cache for `context` positions: a sliding-window visit's ring holds its window (the whole context
/// when that is shorter) and a window's rows past it, a full visit a cell per position.
inline int64_t visit_cells(bool ring, int64_t window, int64_t context) {
    // MF10: the visit cells in pure Blood under BLOOD_MF10_INKLING2_SESSION (mode 2).
#ifdef BLOOD_MF10_INKLING2_SESSION
    if (basalt::core::mf10::blood_mf10_enabled()) {
        int64_t c = (int64_t) basalt::core::mf10::blood_visit_cells(ring, window, context, kDecodeRows);
        if (basalt::core::mf10::last_status() == basalt::core::mf10::Mf10Status::Ok) return c;
    }
#endif
    return ring ? std::min(window, context) + kDecodeRows : context;
}

struct VisitCache {
    void* k = nullptr;                   ///< [cap][kKvHeads][kHeadDim], position p in cell p % cap; fp16 or unit-scale E4M3
    void* v = nullptr;
    int64_t cap = 0;
    bool ring = false;                   ///< a sliding-window visit: cells are positions modulo cap
    float* k_ring = nullptr;             ///< the key convolution's inputs of the last kConvRing positions [kConvRing][1024]
    float* v_ring = nullptr;
    float* a_ring = nullptr;             ///< the attention output's, before its convolution [kConvRing][n_embd]
    float* m_ring = nullptr;             ///< the experts' sum's [kConvRing][n_embd]
};

}  // namespace basalt::models::inkling2
