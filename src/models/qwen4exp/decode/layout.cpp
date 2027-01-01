// src/models/qwen4exp/decode/layout.cpp - the shape checks.  See the header for why this exists.
#include <cstring>
#include <vector>
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/core/m267_blood_qwen4_decode_kv.hpp"

#include <cstdio>

namespace basalt::core {
namespace {

/// A required 2-D shape.  `ne0` is the CONTIGUOUS axis, matching the manifest and `s_gemv`'s convention
/// (`y[o] = sum_i x[i]*W[i][o]`, row o contiguous of length ne0).
struct Want2 {
    const char* suffix;
    int64_t ne0;
    int64_t ne1;
    bool qsa_only;
    bool gdn_only;
};

/// A required element count and ENGINE FORM for a 1-D tensor.
///
/// `kind` is not decoration.  The engine form of a 1-D tensor is whatever `WeightKind` the loader applied -
/// `F32` copies 4 B/elem, `Bf16InF32` re-rounds to 2 - and a consumer that casts either one to `const float*`
/// reads 2x its length.  **THAT IS NOT HYPOTHETICAL: `ffn_gate_inp_shexp.weight` is BF16, so the arena holds
/// 5120 B for 2560 elements, and `shared_expert` read it as f32.  Every one of the 2560 MoE outputs came out
/// non-finite** - a wrong answer loud enough to notice, which is the lucky version.  Reading 5120 B past the
/// end of a tensor inside a 4.5 GiB arena does not fault, so the same mistake on a tensor followed by
/// plausible bytes would have produced plausible logits.
struct Want1 {
    const char* suffix;
    int64_t elements;
    WeightKind kind;
    bool qsa_only;
    bool gdn_only;
};

bool fail(std::string& err, const LayerView& v, const char* suffix, const char* what, int64_t got,
          int64_t want) {
    char buf[512];
    std::snprintf(buf, sizeof buf, "layer %lld: %s %s is %lld, the kernels require %lld",
                  (long long) v.layer(), v.name(suffix).c_str(), what, (long long) got, (long long) want);
    err = buf;
    return false;
}

bool check_one(const WeightTable& t, const ModelGeometry& g, int64_t layer, std::string& err) {
    const LayerView v(t, layer);
    const bool qsa = is_qsa_layer(g, layer);

    // ---- the 2-D tensor set, per layer family
    const Want2 want2[] = {
        // gated residual, EVERY layer - `gr_read` takes w_down (hc_lr, hc_dim) and w_up (hc_lr, hc_dim)
        // after its own transpose, so the pack's orientation is [hc_dim, hc_lr] and [hc_lr, hc_dim].
        {"hc_attn_down.weight", g.hc_dim(), g.hc_lr, false, false},
        {"hc_attn_up.weight", g.hc_lr, g.hc_dim(), false, false},
        {"hc_attn_inject.weight", g.hc_dim(), g.hc, false, false},
        {"hc_ffn_down.weight", g.hc_dim(), g.hc_lr, false, false},
        {"hc_ffn_up.weight", g.hc_lr, g.hc_dim(), false, false},
        {"hc_ffn_inject.weight", g.hc_dim(), g.hc, false, false},
        // the dense feed-forward, EVERY layer of a dense model
        {"ffn_gate.weight", g.n_embd, g.n_ff, false, false},
        {"ffn_up.weight", g.n_embd, g.n_ff, false, false},
        {"ffn_down.weight", g.n_ff, g.n_embd, false, false},
        // MoE, EVERY layer
        {"ffn_gate_inp.weight", g.n_embd, g.n_expert, false, false},
        {"ffn_gate_shexp.weight", g.n_embd, g.ffn_width(), false, false},
        {"ffn_up_shexp.weight", g.n_embd, g.ffn_width(), false, false},
        {"ffn_down_shexp.weight", g.ffn_width(), g.n_embd, false, false},
        // GDN only
        {"attn_qkv.weight", g.n_embd, g.ssm_conv_channels, false, true},
        {"attn_gate.weight", g.n_embd, g.ssm_value_dim, false, true},
        {"ssm_out.weight", g.ssm_value_dim, g.n_embd, false, true},
        {"ssm_conv1d.weight", g.ssm_d_conv, g.ssm_conv_channels, false, true},
        {"ssm_alpha.weight", g.n_embd, g.ssm_v_heads, false, true},
        {"ssm_beta.weight", g.n_embd, g.ssm_v_heads, false, true},
        // QSA only
        {"attn_q.weight", g.n_embd, 2 * g.n_head * g.head_dim, true, false},
        {"attn_k.weight", g.n_embd, g.n_head_kv * g.head_dim, true, false},
        {"attn_v.weight", g.n_embd, g.n_head_kv * g.head_dim, true, false},
        {"attn_output.weight", g.n_head * g.head_dim, g.n_embd, true, false},
        // THE INDEXER.  `q_proj` is the QUERY count and `k_proj` is the KEY width, and they are different
        // numbers - conflating them makes the planner's indexer term 4x too big.
        {"indexer.q_proj.weight", g.n_embd, g.idx_q_heads * g.idx_key_dim, true, false},
        {"indexer.k_proj.weight", g.n_embd, g.idx_key_dim, true, false},
    };
    // (a dense model has the first and none of the routed block's tensors)
    auto dense_only = [](const char* name) { return std::strncmp(name, "ffn_", 4) == 0 && !std::strstr(name, "exps") &&
                                                    !std::strstr(name, "inp") && !std::strstr(name, "shexp"); };
    auto routed_only = [](const char* name) { return std::strstr(name, "inp") || std::strstr(name, "shexp"); };
    for (const Want2& w : want2) {
        if (g.dense() ? routed_only(w.suffix) : dense_only(w.suffix)) continue;
        if (w.qsa_only && !qsa) continue;
        if (w.gdn_only && qsa) continue;
        const WeightRef* r = v.get(w.suffix);
        if (!r) {
            err = "layer " + std::to_string(layer) + ": missing " + v.name(w.suffix);
            return false;
        }
        if (r->ne0 != w.ne0) return fail(err, v, w.suffix, "ne0", r->ne0, w.ne0);
        if (r->ne1 != w.ne1) return fail(err, v, w.suffix, "ne1", r->ne1, w.ne1);
    }

    // ---- the 1-D set.  EVERY ONE OF THESE IS `F32` EXCEPT the shared expert's scalar gate, which is BF16 -
    // and that single exception is the one a reader would not guess, so it is written down rather than
    // inferred from the tensor count.
    const Want1 want1[] = {
        {"hc_attn_norm.weight", g.hc_dim(), WeightKind::F32, false, false},
        {"hc_ffn_norm.weight", g.hc_dim(), WeightKind::F32, false, false},
        {"ffn_gate_inp_shexp.weight", g.n_embd, WeightKind::Bf16InF32, false, false},
        {"ssm_a", g.ssm_v_heads, WeightKind::F32, false, true},
        {"ssm_dt.bias", g.ssm_v_heads, WeightKind::F32, false, true},
        {"ssm_norm.weight", g.ssm_state_size, WeightKind::F32, false, true},
        {"attn_q_norm.weight", g.head_dim, WeightKind::F32, true, false},
        {"attn_k_norm.weight", g.head_dim, WeightKind::F32, true, false},
        {"indexer.q_norm.weight", g.idx_key_dim, WeightKind::F32, true, false},
        {"indexer.k_norm.weight", g.idx_key_dim, WeightKind::F32, true, false},
    };
#ifdef BLOOD_M267_QWEN4_DECODE_KV
    if (basalt::core::m267::blood_qwen4_decode_kv_enabled() && basalt::core::m267::dll_ok()) {   // M278: dll health gate
        // the pure Blood shape validator (m267 mode 15): geometry + the tensors this layer actually holds,
        // checked against the per-suffix expected shapes. C keeps the WeightTable lookup + the err strings.
        const uint64_t geom[18] = {(uint64_t) g.n_embd, (uint64_t) g.n_ff, (uint64_t) g.n_expert,
                                   (uint64_t) g.shared_ff, (uint64_t) g.hc, (uint64_t) g.hc_lr,
                                   (uint64_t) g.ssm_state_size, (uint64_t) g.ssm_v_heads, (uint64_t) g.ssm_d_conv,
                                   (uint64_t) g.ssm_conv_channels, (uint64_t) g.ssm_value_dim, (uint64_t) g.n_head,
                                   (uint64_t) g.n_head_kv, (uint64_t) g.head_dim, (uint64_t) g.idx_q_heads,
                                   (uint64_t) g.idx_key_dim, g.dense() ? 1u : 0u, qsa ? 1u : 0u};
        std::vector<uint64_t> tensors;
        tensors.reserve(35 * 5);
        for (int wi = 0; wi < 25; ++wi) {
            const WeightRef* r = v.get(want2[wi].suffix);
            if (r) {
                tensors.push_back((uint64_t) wi); tensors.push_back((uint64_t) r->ne0);
                tensors.push_back((uint64_t) r->ne1); tensors.push_back((uint64_t) r->elements);
                tensors.push_back((uint64_t) r->kind);
            }
        }
        for (int wi = 0; wi < 10; ++wi) {
            const WeightRef* r = v.get(want1[wi].suffix);
            if (r) {
                tensors.push_back((uint64_t) (25 + wi)); tensors.push_back((uint64_t) r->ne0);
                tensors.push_back((uint64_t) r->ne1); tensors.push_back((uint64_t) r->elements);
                tensors.push_back((uint64_t) r->kind);
            }
        }
        const auto sc = basalt::core::m267::blood_shape_check(geom, (uint64_t) (tensors.size() / 5), tensors.data());
        // M281: sc.ok==0 is a REAL blood shape rejection only when the blood plan ran (status Ok). A blood
        // infra failure (BloodErr/Truncated/Exc/DllFail) returns sc={} (ok=0) but is NOT a real rejection
        // -> fall through (stock: no blood shape check, the layer proceeds), don't fail on the zero default.
        if (basalt::core::m267::m267_last_status() == basalt::core::m267::M267Status::Ok && sc.ok == 0) {
            const int64_t fs = (int64_t) sc.fail_suffix;
            if (sc.fail_code == 1) {
                const char* nm = fs < 25 ? want2[fs].suffix : want1[fs - 25].suffix;
                err = "layer " + std::to_string(layer) + ": missing " + v.name(nm);
            } else if (fs < 25) {
                const WeightRef* r = v.get(want2[fs].suffix);
                const char* what = sc.fail_code == 2 ? "ne0" : "ne1";
                const int64_t got = sc.fail_code == 2 ? (r ? r->ne0 : 0) : (r ? r->ne1 : 0);
                const int64_t want = sc.fail_code == 2 ? want2[fs].ne0 : want2[fs].ne1;
                return fail(err, v, want2[fs].suffix, what, got, want);
            } else {
                const WeightRef* r = v.get(want1[fs - 25].suffix);
                if (sc.fail_code == 4) {
                    return fail(err, v, want1[fs - 25].suffix, "elements", r ? r->elements : 0,
                                want1[fs - 25].elements);
                }
                const uint64_t want_bytes =
                    (uint64_t) want1[fs - 25].elements *
                    (want1[fs - 25].kind == WeightKind::Bf16InF32 ? 2u : 4u);
                char buf[512];
                std::snprintf(buf, sizeof buf,
                              "layer %lld: %s is engine form %d (%llu B), the kernels read it as form %d (%llu B)",
                              (long long) layer, v.name(want1[fs - 25].suffix).c_str(), r ? (int) r->kind : -1,
                              r ? (unsigned long long) r->bytes : 0ull, (int) want1[fs - 25].kind,
                              (unsigned long long) want_bytes);
                err = buf;
            }
            return false;
        }
        return true;
    }
#endif
    for (const Want1& w : want1) {
        if (g.dense() && routed_only(w.suffix)) continue;
        if (w.qsa_only && !qsa) continue;
        if (w.gdn_only && qsa) continue;
        const WeightRef* r = v.get(w.suffix);
        if (!r) {
            err = "layer " + std::to_string(layer) + ": missing " + v.name(w.suffix);
            return false;
        }
        if (r->elements != w.elements) return fail(err, v, w.suffix, "elements", r->elements, w.elements);
        if (r->kind != w.kind) {
            // The byte count is what makes this a REAL check and not a label: a 4 B/elem tensor holds
            // `elements * 4`, a 2 B/elem one holds `elements * 2`, and a consumer reading it as the wrong one
            // walks off the end.
            const uint64_t want_bytes = (uint64_t) w.elements *
                                        (w.kind == WeightKind::Bf16InF32 ? 2u : 4u);
            char buf[512];
            std::snprintf(buf, sizeof buf,
                          "layer %lld: %s is engine form %d (%llu B), the kernels read it as form %d (%llu B)",
                          (long long) layer, v.name(w.suffix).c_str(), (int) r->kind,
                          (unsigned long long) r->bytes, (int) w.kind, (unsigned long long) want_bytes);
            err = buf;
            return false;
        }
    }
    return true;
}

}  // namespace

std::string LayerView::name(const char* suffix) const {
    return "blk." + std::to_string(layer_) + "." + suffix;
}

bool check_all(const WeightTable& table, const ModelGeometry& g, std::string& err) {
    int64_t n_qsa = 0, n_gdn = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        if (!check_one(table, g, l, err)) return false;
        if (is_qsa_layer(g, l)) {
            ++n_qsa;
        } else {
            ++n_gdn;
        }
    }
    // The split is derived twice over in the model definition - the interval and an explicit ratio array -
    // and both give 36 GDN and 12 QSA.  Counting them here is the check that the LAYER TYPE PREDICATE and
    // the pack agree, which no per-tensor shape check can see.
    if (n_qsa != g.n_qsa_layers() || n_gdn != g.n_gdn_layers()) {
        char buf[256];
        std::snprintf(buf, sizeof buf, "layer split is %lld QSA / %lld GDN, the geometry says %lld / %lld",
                      (long long) n_qsa, (long long) n_gdn, (long long) g.n_qsa_layers(),
                      (long long) g.n_gdn_layers());
        err = buf;
        return false;
    }
    return true;
}

}  // namespace basalt::core
