// src/models/mistral5/pack.hpp - the Mistral 5 .basalt pack as the loader sees it: geometry from the meta's gguf_kv, the
// tensor table and the experts layout (tools/convert/checkpoint_mistral5.py writes it).
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/core/mf1_blood_mistral5_pack.hpp"
#include "basalt/models/mistral5/kernels.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

/// The numbers of the tensor types a pack stores.
constexpr int kTypeF32 = 0, kTypeBF16 = 30, kTypeMxfp4 = 39, kTypeMxfp8 = 46;
/// Bytes of an MXFP8 matrix [rows][K] (K a multiple of 128): per 128 values 4 UE8M0 scales, then 128 E4M3 codes.
/// MF1: under BLOOD_MF1_MISTRAL5_PACK=1 the size is decided by pure Blood (mf1_mistral5_pack mode 0);
/// a missing DLL / Blood error falls back to the stock formula below.
inline uint64_t mx8_bytes(int64_t rows, int64_t K) {
#ifdef BLOOD_MF1_MISTRAL5_PACK
    if (basalt::core::mf1::blood_mf1_enabled()) {
        uint64_t v = basalt::core::mf1::blood_mx8_bytes(rows, K);
        if (basalt::core::mf1::last_status() == basalt::core::mf1::Mf1Status::Ok) return v;
    }
#endif
    return (uint64_t) rows * (uint64_t) (K / 128) * 132;
}

/// A sublayer's mixer, by the pattern's letter: M a DeltaProduct, * a sparse attention, - a dense MLP.
enum class Kind : int { Gdp, Sdsa, Mlp };

/// One block of the forward: a mixer (with its shortcut MoE when the pattern follows it with E) or a dense MLP. `layer` is
/// the sublayer index the pack names its tensors by (blk.<layer>.*).
struct Block {
    int layer = 0;
    int mixer = 0;  ///< the number of its mixer, or of the one before an MLP
    Kind kind = Kind::Gdp;
    int moe = -1;   ///< the MoE layer's index among the experts' layers (-1: none)
};

struct Geometry {
    std::string pattern;
    std::vector<Block> blocks;
    int n_embd = 0, n_ff = 0, n_vocab = 0;
    int64_t context_length = 0;
    float rms_eps = 1e-5f;
    // SDSA
    int n_head = 16, head_dim = 256, idx_heads = 4, idx_dim = 128, top_k = 2048;
    float idx_eps = 1e-6f;
    // GDP
    GdpShape gdp;
    // the wide residual
    float max_forget = 0.1f;
    // MoE
    int n_expert = 0, n_used = 0, n_ff_exp = 0, n_latent = 0, n_moe = 0;
    float routed_scale = 1.f, clamp = 16.f;
    // MTP
    int mtp_layers = 0, mtp_depth = 0;
    // vision
    bool vision = false;
    int v_layers = 0, v_width = 0, v_ff = 0, v_heads = 0, v_patch = 0, v_image = 0, v_merge = 0;
    float v_theta = 10000.f;
    int img_token = 10, img_break = 12, img_end = 13;
    int adapter_rank = 0;   ///< the highest rank an adapter has at a place; 0: the start has none

    int sdsa_layers() const {
        int n = 0;
        for (const Block& b : blocks) n += b.kind == Kind::Sdsa;
        return n;
    }
    int gdp_layers() const {
        int n = 0;
        for (const Block& b : blocks) n += b.kind == Kind::Gdp;
        return n;
    }
};

struct TensorRef {
    std::string name;
    int type = 0;
    std::vector<uint64_t> shape;     ///< GGUF order, innermost first
    uint64_t offset = 0;             ///< absolute file offset
    uint64_t bytes = 0;
};

struct ExpertLayer {
    int gu_type = 0, d_type = 0;
    uint64_t offset = 0, blob_bytes = 0;   ///< offset inside the experts section
};

struct Pack {
    core::ModelFile file;
    Geometry geo;
    std::map<std::string, TensorRef> tensors;
    std::vector<ExpertLayer> experts;      ///< per MoE layer, the MTP block's last when it has one
    core::FileRange experts_range;

    const TensorRef* find(const std::string& n) const {
        auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second;
    }
};

/// The blocks of a layer pattern (M, *, - and E letters); false with `err` on a letter or order this engine does not run.
bool parse_pattern(const std::string& pattern, std::vector<Block>& blocks, int& n_moe, std::string& err);

/// Opens the pack and fills `p`. False with `err` when it is not a Mistral 5 pack, is malformed or has a layout this engine
/// does not run.
bool open_pack(const std::string& path, Pack& p, std::string& err);

// Expert cache admission policy and per-layer slot weights (28 routed layers, then the MTP block) shared by one-card
// ExpertTier and tensor-mode TpExpertStore.
constexpr int kAdmitUses = 2;
constexpr int kClaimsPerRow = 128;
constexpr int kVictimHalfLife = 256;
constexpr int kAdmitMargin = 2;
constexpr float kLayerSlotWeights[29] = {1.412f, 1.412f, 1.412f, 1.265f, 1.353f, 1.294f, 1.0f,   0.971f, 1.088f, 0.824f,
                                         0.882f, 0.824f, 0.912f, 0.853f, 1.0f,   0.735f, 0.971f, 0.794f, 1.059f, 1.0f,
                                         0.941f, 0.735f, 0.794f, 0.794f, 0.824f, 0.824f, 0.971f, 1.059f, 1.9f};

// MF1: the expert-admission + pack-geometry planning the loader / ExpertTier / TpExpertStore read. Under
// BLOOD_MF1_MISTRAL5_PACK=1 these are decided by pure Blood (mf1_mistral5_pack modes 1-7); a missing DLL /
// Blood error falls back to the stock constants / formula. The stock values mirror kAdmitUses /
// kClaimsPerRow / kVictimHalfLife / kAdmitMargin above, kPromoteCap (tp_experts_impl.hpp) and the
// Kind enum (Gdp 0, Sdsa 1, Mlp 2) for the geometry counts.
constexpr int kPromoteCapMf1 = 1024;   // mirrors tp_experts_impl.hpp kPromoteCap

/// admit_claims(n_rows) = kAdmitUses * ceil(n_rows / kClaimsPerRow) (the ExpertTier admission claims).
inline uint64_t admit_claims(int64_t n_rows) {
#ifdef BLOOD_MF1_MISTRAL5_PACK
    if (basalt::core::mf1::blood_mf1_enabled()) {
        uint64_t v = basalt::core::mf1::blood_admit_claims(n_rows);
        if (basalt::core::mf1::last_status() == basalt::core::mf1::Mf1Status::Ok) return v;
    }
#endif
    if (n_rows <= 0) return 0;
    return (uint64_t) kAdmitUses * (((uint64_t) n_rows + kClaimsPerRow - 1) / (uint64_t) kClaimsPerRow);
}

/// promote_cap(kept_n) = min(kClaimsPerRow * max(kept_n, 1), kPromoteCap) (tp_experts_impl.hpp:368).
inline int promote_cap(int kept_n) {
#ifdef BLOOD_MF1_MISTRAL5_PACK
    if (basalt::core::mf1::blood_mf1_enabled()) {
        int64_t v = basalt::core::mf1::blood_promote_cap(kept_n);
        if (basalt::core::mf1::last_status() == basalt::core::mf1::Mf1Status::Ok) return (int) v;
    }
#endif
    int cap = kClaimsPerRow * (kept_n > 1 ? kept_n : 1);
    return cap < kPromoteCapMf1 ? cap : kPromoteCapMf1;
}

/// slot_weight(layer) = kLayerSlotWeights[layer] (f32); layer out of [0,29) -> 0 (a Blood reject, not a DllFail).
inline float slot_weight(int layer) {
#ifdef BLOOD_MF1_MISTRAL5_PACK
    if (basalt::core::mf1::blood_mf1_enabled()) {
        uint32_t bits = basalt::core::mf1::blood_slot_weight(layer);
        if (basalt::core::mf1::last_status() == basalt::core::mf1::Mf1Status::Ok)
            return *reinterpret_cast<float*>(&bits);
    }
#endif
    if (layer < 0 || layer >= 29) return 0.f;
    return kLayerSlotWeights[layer];
}

/// admit_margin() = kAdmitMargin.
inline int admit_margin() {
#ifdef BLOOD_MF1_MISTRAL5_PACK
    if (basalt::core::mf1::blood_mf1_enabled()) {
        int v = basalt::core::mf1::blood_admit_margin();
        if (basalt::core::mf1::last_status() == basalt::core::mf1::Mf1Status::Ok) return v;
    }
#endif
    return kAdmitMargin;
}

/// victim_half_life() = kVictimHalfLife.
inline int victim_half_life() {
#ifdef BLOOD_MF1_MISTRAL5_PACK
    if (basalt::core::mf1::blood_mf1_enabled()) {
        int v = basalt::core::mf1::blood_victim_half_life();
        if (basalt::core::mf1::last_status() == basalt::core::mf1::Mf1Status::Ok) return v;
    }
#endif
    return kVictimHalfLife;
}

/// geometry_layer_counts(kinds): the Sdsa (kind==1) / Gdp (kind==0) layer counts (Geometry::sdsa_layers / gdp_layers).
inline void geometry_layer_counts(const std::vector<int>& kinds, int& sdsa, int& gdp) {
#ifdef BLOOD_MF1_MISTRAL5_PACK
    if (basalt::core::mf1::blood_mf1_enabled()) {
        std::vector<int64_t> k(kinds.begin(), kinds.end());
        int64_t s = 0, g = 0;
        basalt::core::mf1::blood_geometry_layer_counts(k, s, g);
        if (basalt::core::mf1::last_status() == basalt::core::mf1::Mf1Status::Ok) { sdsa = (int) s; gdp = (int) g; return; }
    }
#endif
    sdsa = 0; gdp = 0;
    for (int kind : kinds) { if (kind == 1) sdsa++; if (kind == 0) gdp++; }
}

}  // namespace basalt::models::mistral5
