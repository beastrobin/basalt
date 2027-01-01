// src/models/mistral5/places.hpp - what an adapter may change in a Mistral 5 model.
#pragma once

#include "basalt/adapter/adapter.hpp"
#include "basalt/core/mf1_blood_mistral5_pack.hpp"

namespace basalt::models::mistral5 {

struct Geometry;

/// A layer's places, a layer being a mixer (DeltaProduct or sparse attention) with the MLP or the experts after it. Gate is a
/// DeltaProduct's; Up and Down are the dense MLP's or the shared expert's, LatDown and LatUp the projections into and out of
/// the routed experts' width; Stream is the residual after the layer. The three After are steps on the output of what writes
/// the residual, after the steps beside it.
enum class At : int { Q, K, V, Gate, Out, Up, Down, LatDown, LatUp, OutAfter, DownAfter, LatUpAfter, Stream, kCount };
/// MF1: under BLOOD_MF1_MISTRAL5_PACK=1 the place index is decided by pure Blood (mf1_mistral5_pack mode 6);
/// a missing DLL / Blood error falls back to the stock mixer * At::kCount + at.
inline int place_of(int mixer, At at) {
#ifdef BLOOD_MF1_MISTRAL5_PACK
    if (basalt::core::mf1::blood_mf1_enabled()) {
        int v = basalt::core::mf1::blood_place_index(mixer, (int) at);
        if (basalt::core::mf1::last_status() == basalt::core::mf1::Mf1Status::Ok) return v;
    }
#endif
    return mixer * (int) At::kCount + (int) at;
}

adapter::Places adapter_places(const Geometry& g);

}  // namespace basalt::models::mistral5
