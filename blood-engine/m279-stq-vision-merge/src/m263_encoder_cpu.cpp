// src/vision/encoder_cpu.cpp - see basalt/vision/encoder_cpu.hpp.
#include "basalt/vision/encoder_cpu.hpp"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstring>
#include <thread>
#include <utility>

#include "basalt/platform/compiler.hpp"

#include "cpu_pool.hpp"
#include "gemm_cpu.hpp"
#include "hy4_weights.hpp"

// M263: the m263_host dll (m263_host.dll, bbm263h) - the encoder context shape / layer parameter
// organization (the pure host derived dims), in Blood.
extern "C" {
void m263_set_ctx(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
int64_t m263_ctx_dims();
}

namespace basalt::vision {

// M212: the RoPE TABLE + ROTATION + position-interpolation callback hooks, integrated into ONE
// actual CPU encoder candidate (three independent opt-ins, default stock). g_m212_table routes the
// RoPE table computation (the cos/sin + the position coordinates) through the Blood callback; g_m212_rot
// routes the RoPE rotation (the q/k 2D rotary, per layer) through the Blood callback; g_m212_pos routes
// the position interpolation (the bilinear position embedding + the bpatch add, the real pos_/bpatch_
// weights) through the Blood callback. The stock GEMM/attention/layer_norm/gelu/residual stay untouched;
// null = the stock ops, as-is. m212_host.cpp sets these to the Blood callbacks (the m212_*.dll cdylibs).
int (*g_m212_table)(int n, int gx, float ts, float* rc, float* rs) = nullptr;
int g_m212_table_calls = 0;
int (*g_m212_rot)(const float* x, const float* rc, const float* rs, float* y, int rows, int E, int H, int D) = nullptr;
int g_m212_rot_calls = 0;
int (*g_m212_pos)(const float* x, const float* pos, const float* bpatch, int n, int E, int gx, int gy, int S) = nullptr;
int g_m212_pos_calls = 0;
int g_m212_err = 0;   // the first named callback error this encode saw (0 ok)

// M221: the layer_norm + gelu (the M202 LN/gelu) + the attention softmax (the M217) hooks, integrated
// with the M212 RoPE table/rot/pos into ONE candidate - SIX independent opt-ins, default stock. The
// LN hook routes the whole-tensor layer_norm (ln1/ln2/post_ln, 2*layers+1 per encode); the gelu hook
// routes the ffn gelu (per layer) + the merge gelu (the same gelu_exact formula, layers+1 per encode);
// the softmax hook routes the attend_all row normalization (per (head, block), 27*heads*nqb per encode,
// the g_m217_softmax_calls counter is atomic - the hook fires inside parallel_for(T, H*nqb)). All six
// share g_m212_err (the first named callback error). null = the stock ops, as-is.
int (*g_m202_ln)(const float* x, const float* w, const float* b, float* y, int rows, int n, float eps) = nullptr;
int g_m202_ln_calls = 0;
int (*g_m202_gelu)(const float* x, const float* b, float* y, int rows, int C) = nullptr;
int g_m202_gelu_calls = 0;
int (*g_m217_softmax)(float* s, int rows, int n, float kq) = nullptr;
std::atomic<int> g_m217_softmax_calls{0};

// M223: the residual add + the merge output bias hooks, added to the M221 six-op candidate - two more
// independent opt-ins (default stock), EIGHT total. g_m223_residual routes the residual add (the
// x += tmp + b, the attention residual with bo + the ffn residual with bdown, 2 per layer = 54 per
// encode); g_m223_merge routes the merge output bias add (the out += bm2, the final merge step, 1 per
// encode). The stock GEMM stays (the original library). All eight share g_m212_err. null = stock,
// as-is. m223_host.cpp / the pipeline set these to the Blood callbacks (the m223_*.dll cdylibs).
int (*g_m223_residual)(float* x, const float* tmp, const float* b, int n, int E) = nullptr;
int g_m223_residual_calls = 0;
int (*g_m223_merge)(float* out, const float* bm2, int m, int P) = nullptr;
int g_m223_merge_calls = 0;

// M227: the TENSOR LAYOUT (张量布局) hook - the native Blood master-control boundary. The attend_all
// qkv [n][3E] -> k [H][n][D] + v [H][D][n] (transposed) split + transpose (the layout transformation
// that prepares kh/vt for the attention gemm), src/vision/encoder_cpu.cpp:110-117. NOT a re-wrapped
// add - it is the tensor layout orchestration (the split + the per-head reshape + the v transpose).
// Fires once per attend_all call (per layer, 27 per encode). The q*k^T + *v gemm stay stock (the
// original library). All nine hooks share g_m212_err. null = stock, as-is.
int (*g_m227_layout)(const float* qkv, float* kh, float* vt, int n, int E, int H, int D) = nullptr;
int g_m227_layout_calls = 0;

// M229: the ATTENTION OUTPUT HEAD TRANSPOSE (attention 输出 head 转置) hook - the attend_all att
// scatter (src/vision/encoder_cpu.cpp:148): the per-head attention output oc [rows][D] scattered to
// att [(q0+r)*E + hd*D .. +D] (the head concatenation into att [n][E], the strided scatter at the head
// offset hd*D, stride E). This is the attention OUTPUT head orchestration (M227 did the qkv k/v INPUT
// split + transpose; this is the output head concatenation - not repeating the qkv layout). It is a
// pure strided copy (no arithmetic), so Blood == stock BITWISE. Fires per (head, block) = H*nqb per
// layer = 27*H*nqb per encode (the g_m229_head_scatter_calls counter is atomic - the hook fires inside
// parallel_for(T, H*nqb)). The q*k^T + *v gemm stay stock. All ten hooks share g_m212_err. null =
// stock, as-is.
int (*g_m229_head_scatter)(const float* oc, float* att, int q0, int hd, int rows, int D, int E) = nullptr;
std::atomic<int> g_m229_head_scatter_calls{0};

// M235: the ATTENTION Q INPUT GATHER (attention q 输入 gather) hook - the attend_all q gather
// (src/vision/encoder_cpu.cpp:79): the per-(head, block) strided gather of the q block from qkv [n][3E]
// (at the head offset hd*D, stride 3E) into qc [rows][D] (the q input for the q*k^T gemm). This
// completes the attention I/O orchestration (M227 did the k/v INPUT split + transpose; M229 did the
// att OUTPUT head concatenation; this is the q INPUT gather - not repeating the qkv k/v layout). It is
// a pure strided copy (no arithmetic), so Blood == stock BITWISE. Fires per (head, block) = H*nqb per
// layer = 27*H*nqb per encode (the g_m235_q_gather_calls counter is atomic - the hook fires inside
// parallel_for(T, H*nqb)). The q*k^T + *v gemm stay stock. All eleven hooks share g_m212_err. null =
// stock, as-is.
int (*g_m235_q_gather)(const float* qkv, float* qc, int q0, int hd, int rows, int D, int E) = nullptr;
std::atomic<int> g_m235_q_gather_calls{0};

// M239: the QKV BROADCAST BIAS ADD (qkv 广播偏置加) hook - the encoder's qkv bias add
// (src/vision/encoder_cpu.cpp:405): r[i] += L.bqkv[i] for i in 0..3E-1, per token t (the qkv
// projection bias, a broadcast add - the same bqkv added to every token's qkv row [3E]). This is the
// LAST explicit encoder non-GEMM host step (the M235 eleven ops + this = TWELVE). It is a pure add
// (no arithmetic beyond the add), so Blood == stock BITWISE (IEEE f32 add). Fires per layer = 27 per
// encode (the hook replaces the whole parallel_for(T, n) qkv-bias block, called once per layer). The
// q*k^T + *v gemm + the qkv gemm stay stock. All twelve hooks share g_m212_err. null = stock, as-is.
int (*g_m239_qkv_bias)(float* qkv, const float* bqkv, int n, int E) = nullptr;
std::atomic<int> g_m239_qkv_bias_calls{0};

// M244: the WHOLE-ENCODER GRAPH ORCHESTRATION IN BLOOD. g_m244_blood_graph (set by the host) switches
// the encode to the Blood-orchestrated control flow (the embed -> RoPE table -> layer loop -> merge,
// with each layer's attention -> FFN scheduled by Blood). The C++ keeps the mature GEMM (the Blood
// orchestration calls it via the thin ABI m244_gemm_bf16w / m244_gemm_f32w) + the op hooks (the M235/
// M239 twelve). The op order is preserved exactly, so the Blood-orchestrated GENI is BITWISE identical
// to the M239 all_twelve GENI. null/0 = the M239 C++ control flow (the stock path).
int g_m244_blood_graph = 0;
int g_m244_graph_entry_calls = 0;  // M263: the number of Blood graph encodes (the graph entry count)
extern "C" {
void m244_set_context(uint64_t p16, uint64_t x, uint64_t h, uint64_t qkv, uint64_t att, uint64_t tmp,
        uint64_t ffn, uint64_t kh, uint64_t vt, uint64_t mid, uint64_t out, uint64_t qc, uint64_t sc,
        uint64_t oc, uint64_t rc, uint64_t rs, uint64_t wpatch, uint64_t pos, uint64_t bpatch,
        uint64_t postw, uint64_t postb, uint64_t bm0, uint64_t bm2, uint64_t wm0, uint64_t wm2,
        const void* layers, int n, int E, int F, int H, int D, int gx, int gy, int layers_n, int m, int P,
        int T, int S, int QB, int nqb, float eps, float kq, float ts, int round_);
int m244_run_encode();
}

namespace {

float f16_round(float x) { return platform::f16_round(x); }

template <class Fn>
void parallel_for(int threads, int n, Fn&& fn) {
    vision_parallel_for(n, threads, std::forward<Fn>(fn));
}

float gelu_erf(float x) { return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f)); }

float gelu_exact(float x) {
    return 0.5f * x * (1.0f + tanhf(0.79788456080286535587989211986876f * x * (1.0f + 0.044715f * x * x)));
}

// the reference's table version: fp16 in, fp16 out, flat outside +-10
float gelu_f16(float x) {
    if (x <= -10.f) return 0.f;
    if (x >= 10.f) return x;
    return f16_round(gelu_exact(f16_round(x)));
}

void layer_norm(const float* x, const float* w, const float* b, float* y, int rows, int n, float eps, int threads) {
    // M221: the LN opt-in routes the whole-tensor layer_norm through the Blood callback (one call)
    if (g_m202_ln) {
        int rc = g_m202_ln(x, w, b, y, rows, n, eps);
        ++g_m202_ln_calls;
        if (rc != 0 && g_m212_err == 0) g_m212_err = rc;
        return;
    }
    parallel_for(threads, rows, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const float* xr = x + (size_t) r * n;
            float* yr = y + (size_t) r * n;
            double sum = 0;
            for (int i = 0; i < n; ++i) sum += xr[i];
            const float mean = (float) (sum / n);
            double sq = 0;
            for (int i = 0; i < n; ++i) { const float d = xr[i] - mean; sq += (double) d * d; }
            const float scale = 1.0f / sqrtf((float) (sq / n) + eps);
            for (int i = 0; i < n; ++i) yr[i] = (xr[i] - mean) * scale * w[i] + b[i];
        }
    });
}

// Attention of every token over every token from the rows of q, k, v [n][3E] (H heads of E / H): per head, blocks of 64
// queries against all keys as two products. kh and vt are scratch of n * E floats each.
void attend_all(const float* qkv, int n, int E, int H, float kq, std::vector<float>& kh, std::vector<float>& vt, float* att,
                int T) {
    const int D = E / H, QB = 64, nqb = (n + QB - 1) / QB;
    // M227: the tensor layout opt-in routes the qkv [n][3E] -> k [H][n][D] + v [H][D][n] (transposed)
    // split + transpose through the Blood callback (the layout transformation that prepares kh/vt for
    // the attention gemm); the q*k^T + *v gemm stay stock. Fires once per attend_all call (per layer).
    if (g_m227_layout) {
        int lrc = g_m227_layout(qkv, kh.data(), vt.data(), n, E, H, D);
        ++g_m227_layout_calls;
        if (lrc != 0 && g_m212_err == 0) g_m212_err = lrc;
    } else {
        parallel_for(T, H, [&](int h0, int h1) {
            for (int hd = h0; hd < h1; ++hd)
                for (int t = 0; t < n; ++t) {
                    const float* r = &qkv[(size_t) t * 3 * E + hd * D];
                    std::memcpy(&kh[((size_t) hd * n + t) * D], r + E, D * sizeof(float));
                    for (int i = 0; i < D; ++i) vt[((size_t) hd * D + i) * n + t] = r[2 * E + i];
                }
        });
    }
    parallel_for(T, H * nqb, [&](int a0, int a1) {
        const size_t qd_need = static_cast<size_t>(QB) * D;
        const size_t sc_need = static_cast<size_t>(QB) * n;
        thread_local std::vector<float> qc, sc, oc;
        if (qc.size() < qd_need) qc.resize(qd_need);
        if (sc.size() < sc_need) sc.resize(sc_need);
        if (oc.size() < qd_need) oc.resize(qd_need);
        for (int a = a0; a < a1; ++a) {
            const int hd = a / nqb, q0 = (a % nqb) * QB, rows = std::min(QB, n - q0);
            // M235: the attention q input gather opt-in routes the q gather (the per-(head, block)
            // strided gather of the q block from qkv [n][3E] at the head offset hd*D, stride 3E, into
            // qc [rows][D], the q input for the q*k^T gemm) through the Blood callback; the q*k^T gemm
            // below stays stock
            if (g_m235_q_gather) {
                int qrc = g_m235_q_gather(qkv, qc.data(), q0, hd, rows, D, E);
                ++g_m235_q_gather_calls;
                if (qrc != 0 && g_m212_err == 0) g_m212_err = qrc;
            } else {
                for (int r = 0; r < rows; ++r) std::memcpy(&qc[(size_t) r * D], &qkv[(size_t) (q0 + r) * 3 * E + hd * D], D * sizeof(float));
            }
            gemm_f32w(qc.data(), &kh[(size_t) hd * n * D], sc.data(), rows, n, D, 1);
            // M221: the softmax opt-in routes the row normalization (the scale kq + the max subtraction
            // + the exp(s-max) + the sum + the normalize) through the Blood callback (the sc block
            // [rows][n] scores, in-place). The q*k^T (the gemm above) + the *v (the gemm below) stay stock.
            if (g_m217_softmax) {
                int src2 = g_m217_softmax(sc.data(), rows, n, kq);
                ++g_m217_softmax_calls;
                if (src2 != 0 && g_m212_err == 0) g_m212_err = src2;
            } else {
                for (int r = 0; r < rows; ++r) {
                    float* s = &sc[(size_t) r * n];
                    float mx = -INFINITY;
                    for (int u = 0; u < n; ++u) { s[u] *= kq; mx = std::max(mx, s[u]); }
                    float sum = 0;
                    for (int u = 0; u < n; ++u) { s[u] = expf(s[u] - mx); sum += s[u]; }
                    const float inv = 1.0f / sum;
                    for (int u = 0; u < n; ++u) s[u] *= inv;
                }
            }
            gemm_f32w(sc.data(), &vt[(size_t) hd * D * n], oc.data(), rows, D, n, 1);
            // M229: the attention output head transpose opt-in routes the att scatter (the per-head oc
            // [rows][D] -> att [(q0+r)*E + hd*D, the head concatenation into att [n][E], the strided
            // scatter at the head offset) through the Blood callback; the *v gemm above stays stock
            if (g_m229_head_scatter) {
                int hrc = g_m229_head_scatter(oc.data(), att, q0, hd, rows, D, E);
                ++g_m229_head_scatter_calls;
                if (hrc != 0 && g_m212_err == 0) g_m212_err = hrc;
            } else {
                for (int r = 0; r < rows; ++r) std::memcpy(&att[(size_t) (q0 + r) * E + hd * D], &oc[(size_t) r * D], D * sizeof(float));
            }
        }
    });
}

}  // namespace

bool CpuEncoder::init(const Mmproj& mp, int threads, bool round_bf16, bool f16_quirks, std::string& err) {
    mp_ = nullptr;
    layers_.clear();
    wpatch_.clear();
    wpatch2_.clear();
    own_w_.clear();
    own_b_.clear();
    cls_row_.clear();
    bpatch_ = pos_ = postw_ = postb_ = bm0_ = bm2_ = newline_ = nullptr;
    wm0_ = wm2_ = nullptr;
    hy4_ = false;
    cls_ = false;
    edge_ = 48;
    f16_ = f16_quirks;
    threads_ = threads > 0 ? threads : (int) std::max(1u, std::thread::hardware_concurrency());
    round_ = round_bf16;
    const Hparams& h = mp.hp();
    if (mp.find("v.class_embd")) {
        if (!init_cls(mp, err)) return false;
        mp_ = &mp;
        return true;
    }
    if (h.embd != 1152 || h.heads != 16 || h.patch != 16 || h.ffn != 4304 || h.merge != 2 || h.layers < 1 || h.proj <= 0) {
        err = "unexpected projector hyper-parameters";
        return false;
    }
    const int64_t E = h.embd, F = h.ffn;
    hy4_ = mp.projector() == "hy_v4_flash";
    auto f32 = [&](const std::string& n, int64_t e) { const auto* t = mp.need(n, 0, e, err); return t ? (const float*) t->data : nullptr; };
    auto b16 = [&](const std::string& n, int64_t e) { const auto* t = mp.need(n, 30, e, err); return t ? (const uint16_t*) t->data : nullptr; };
    const float *w0 = f32("v.patch_embd.weight", E * 768), *w1 = hy4_ ? w0 : f32("v.patch_embd.weight.1", E * 768);
    bpatch_ = f32("v.patch_embd.bias", E);
    if (hy4_) {
        const TensorRef* pt = mp.find("v.position_embd.weight");
        const int64_t rows = pt && pt->ne.size() == 2 && pt->ne[0] == E ? pt->ne[1] : 0;
        edge_ = (int) std::lround(std::sqrt((double) rows));
        if (edge_ < 2 || (int64_t) edge_ * edge_ != rows) { err = "the position table of the projector is not a square grid"; return false; }
        pos_ = f32("v.position_embd.weight", E * rows);
        postw_ = f32("mm.pre_norm.weight", E);
        postb_ = postw_;
        newline_ = f32("v.image_newline", h.proj);
        if (!newline_) return false;
    } else {
        pos_ = f32("v.position_embd.weight", E * 2304);
        postw_ = f32("v.post_ln.weight", E);
        postb_ = f32("v.post_ln.bias", E);
    }
    bm0_ = f32("mm.0.bias", 4 * E);
    bm2_ = f32("mm.2.bias", h.proj);
    if (hy4_) {
        own_w_.resize(2);
        own_w_[0].resize((size_t) 4 * E * 4 * E);
        own_w_[1].resize((size_t) 4 * E * h.proj);
        if (!hy4::merge_matrix(mp, (int) E, own_w_[0].data(), err) || !hy4::out_matrix(mp, (int) E, h.proj, own_w_[1].data(), err)) return false;
        wm0_ = own_w_[0].data();
        wm2_ = own_w_[1].data();
    } else {
        wm0_ = b16("mm.0.weight", 4 * E * 4 * E);
        wm2_ = b16("mm.2.weight", 4 * E * h.proj);
    }
    if (!w0 || !w1 || !bpatch_ || !pos_ || !postw_ || !postb_ || !bm0_ || !bm2_ || !wm0_ || !wm2_) return false;
    wpatch_.resize((size_t) E * 768);
    for (size_t i = 0; i < wpatch_.size(); ++i) wpatch_[i] = hy4_ ? w0[i] : w0[i] + w1[i];
    wpatch2_.resize(hy4_ ? 0 : (size_t) E * 1536);
    for (int64_t e = 0; !hy4_ && e < E; ++e)
        for (int c = 0; c < 3; ++c) {
            std::memcpy(&wpatch2_[(size_t) e * 1536 + c * 512], w0 + e * 768 + c * 256, 256 * sizeof(float));
            std::memcpy(&wpatch2_[(size_t) e * 1536 + c * 512 + 256], w1 + e * 768 + c * 256, 256 * sizeof(float));
        }
    layers_.resize(h.layers);
    for (int l = 0; l < h.layers; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        Layer& L = layers_[l];
        L.ln1w = f32(p + "ln1.weight", E);
        L.ln1b = f32(p + "ln1.bias", E);
        L.ln2w = f32(p + "ln2.weight", E);
        L.ln2b = f32(p + "ln2.bias", E);
        if (hy4_) {   // q, k and v are three tensors in the file, one product here
            own_w_.emplace_back((size_t) 3 * E * E);
            own_b_.emplace_back((size_t) 3 * E);
            static const char* const qkv[3] = {"attn_q", "attn_k", "attn_v"};
            for (int i = 0; i < 3; ++i) {
                const uint16_t* w = b16(p + qkv[i] + ".weight", E * E);
                const float* b = f32(p + qkv[i] + ".bias", E);
                if (!w || !b) return false;
                std::memcpy(&own_w_.back()[(size_t) i * E * E], w, (size_t) E * E * 2);
                std::memcpy(&own_b_.back()[(size_t) i * E], b, (size_t) E * 4);
            }
            L.wqkv = own_w_.back().data();
            L.bqkv = own_b_.back().data();
        } else {
            L.bqkv = f32(p + "attn_qkv.bias", 3 * E);
        }
        L.bo = f32(p + "attn_out.bias", E);
        L.bup = f32(p + "ffn_up.bias", F);
        L.bdown = f32(p + "ffn_down.bias", E);
        if (!hy4_) L.wqkv = b16(p + "attn_qkv.weight", 3 * E * E);
        L.wo = b16(p + "attn_out.weight", E * E);
        L.wup = b16(p + "ffn_up.weight", F * E);
        L.wdown = b16(p + "ffn_down.weight", E * F);
        if (!L.ln1w || !L.ln1b || !L.ln2w || !L.ln2b || !L.bqkv || !L.bo || !L.bup || !L.bdown || !L.wqkv || !L.wo ||
            !L.wup || !L.wdown)
            return false;
    }
    mp_ = &mp;
    return true;
}

bool CpuEncoder::encode(const std::vector<float>& patches, Size canvas, std::vector<float>& out, const TapFn& tap) {
    if (mp_ == nullptr || cls_) return false;
    if (canvas.w <= 0 || canvas.h <= 0 || canvas.w % 32 != 0 || canvas.h % 32 != 0) return false;
    const Hparams& hp = mp_->hp();
    const int E = hp.embd, F = hp.ffn, H = hp.heads, D = E / H, gx = canvas.w / 16, gy = canvas.h / 16;
    if ((int64_t) gx * gy > INT_MAX) return false;
    const int n = gx * gy;
    const bool pair = !hy4_ && patches.size() == (size_t) n * 1536;   // a video group: the two taps apart
    if (!pair && patches.size() != (size_t) n * 768) return false;
    std::vector<float> x((size_t) n * E), h((size_t) n * E), qkv((size_t) n * 3 * E), att((size_t) n * E),
        tmp((size_t) n * E), ffn((size_t) n * F), attk((size_t) H * n * D), attv((size_t) H * D * n);
    const int T = threads_;

    // M244: the Blood-orchestrated encode (the whole graph orchestration in Blood). The C++ sets up the
    // context (the buffer + weight pointers + the dims) + calls the Blood orchestration (m244_run_encode),
    // which orchestrates the embed -> RoPE table -> layer loop -> merge. The op order is preserved exactly
    // (the same ops in the same order as the C++ control flow), so the GENI is bitwise identical to the
    // M239 all_twelve GENI. The C++ keeps the mature GEMM (the Blood orchestration calls it via the ABI).
    if (g_m244_blood_graph) {
        // M263: the encoder context shape / layer parameter organization in Blood (the pure host derived
        // dims m/P/QBg/nqbg/kqg/tsg/Sg). The C ABI accessor (m244_set_context) + the actual allocation
        // (the buffers below) + the mature GEMM stay. The Blood code computes the derived dims; the raw
        // memory write stays in C (m263_write_u64_le / m263_write_f32).
        uint64_t ctx_dims[8] = {0};
        m263_set_ctx((uint64_t)n, (uint64_t)D, (uint64_t)(hy4_ ? 1 : 0), (uint64_t)edge_, (uint64_t)hp.proj, (uint64_t)ctx_dims);
        if (m263_ctx_dims() != 0) return false;
        const int m = (int)ctx_dims[0], P = (int)ctx_dims[1], QBg = (int)ctx_dims[2], nqbg = (int)ctx_dims[3];
        const float kqg = *(const float*)&ctx_dims[4];
        const float tsg = *(const float*)((const char*)&ctx_dims[4] + 4);
        const int Sg = (int)ctx_dims[5];
        std::vector<float> mid((size_t) m * 4 * E), outv((size_t) m * P);
        std::vector<float> qc((size_t) QBg * D), sc((size_t) QBg * n), oc((size_t) QBg * D);
        std::vector<float> rc((size_t) n * 36), rs((size_t) n * 36);
        std::vector<float> p16g(patches);
        if (f16_) for (float& v : p16g) v = f16_round(v);
        m244_set_context((uint64_t)p16g.data(), (uint64_t)x.data(), (uint64_t)h.data(), (uint64_t)qkv.data(),
                         (uint64_t)att.data(), (uint64_t)tmp.data(), (uint64_t)ffn.data(), (uint64_t)attk.data(),
                         (uint64_t)attv.data(), (uint64_t)mid.data(), (uint64_t)outv.data(), (uint64_t)qc.data(),
                         (uint64_t)sc.data(), (uint64_t)oc.data(), (uint64_t)rc.data(), (uint64_t)rs.data(),
                         (uint64_t)wpatch_.data(), (uint64_t)pos_, (uint64_t)bpatch_, (uint64_t)postw_,
                         (uint64_t)postb_, (uint64_t)bm0_, (uint64_t)bm2_, (uint64_t)wm0_, (uint64_t)wm2_,
                         layers_.data(), n, E, F, H, D, gx, gy, hp.layers, m, P, T, Sg, QBg, nqbg,
                         hp.eps, kqg, tsg, round_);
        ++g_m244_graph_entry_calls;
        if (m244_run_encode() != 0) return false;
        out.assign(outv.begin(), outv.end());
        if (tap) tap("out", out.data(), out.size());
        return true;
    }

    // patch embedding + bilinear position embedding, rows in merge order
    std::vector<float> p16(patches);
    if (f16_) for (float& v : p16) v = f16_round(v);
    if (pair) gemm_f32w(p16.data(), wpatch2_.data(), x.data(), n, E, 1536, T);
    else gemm_f32w(p16.data(), wpatch_.data(), x.data(), n, E, 768, T);
    {
        const int S = hy4_ ? edge_ : 48;
        auto src = [&](int axis_out, int axis_in, int i, int& i0, int& i1, float& d) {
            if (hy4_) {   // the reference's scale factor (size + 0.1) / S, align_corners false (torch's upsample_bilinear2d)
                if (axis_out == axis_in) { i0 = i1 = i; d = 0.0f; return; }   // torch copies an axis whose size is unchanged
                const float inv = (float) (1.0 / (((double) axis_out + 0.1) / axis_in));
                const float v = std::max(inv * ((float) i + 0.5f) - 0.5f, 0.0f);
                const int a = std::min((int) floorf(v), axis_in - 1);
                i0 = a;
                i1 = a + (a < axis_in - 1 ? 1 : 0);
                d = std::max(0.0f, std::min(v - (float) a, 1.0f));
                return;
            }
            float sf = (float) axis_out / axis_in;
            if (axis_out > 1 && axis_in > 1) sf = (float) (axis_out - 1) / (axis_in - 1);
            const float v = (float) i / sf;
            int64_t a = (int64_t) floorf(v), b = a + 1;
            a = std::max<int64_t>(0, std::min<int64_t>(a, axis_in - 1));
            b = std::max<int64_t>(0, std::min<int64_t>(b, axis_in - 1));
            d = std::max(0.0f, std::min(v - (float) a, 1.0f));
            i0 = (int) a;
            i1 = (int) b;
        };
        // M212: the position-interpolation opt-in routes the bilinear position embedding + the bpatch
        // add through the Blood callback (the real pos_/bpatch_ weights); the grid coordinate src() +
        // the bilinear pe are reimplemented in Blood. S is 48 (non-hy4).
        if (g_m212_pos) {
            int prc = g_m212_pos(x.data(), pos_, bpatch_, n, E, gx, gy, S);
            ++g_m212_pos_calls;
            if (prc != 0 && g_m212_err == 0) g_m212_err = prc;
        } else {
            parallel_for(T, n, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    const int g = t / 4, r = t % 4;
                    const int py = (g / (gx / 2)) * 2 + r / 2, px = (g % (gx / 2)) * 2 + r % 2;
                    int x0, x1, y0, y1;
                    float dx, dy;
                    src(gx, S, px, x0, x1, dx);
                    src(gy, S, py, y0, y1, dy);
                    float* row = &x[(size_t) t * E];
                    for (int c = 0; c < E; ++c) {
                        const float a = pos_[((size_t) y0 * S + x0) * E + c], b = pos_[((size_t) y0 * S + x1) * E + c],
                                    cc = pos_[((size_t) y1 * S + x0) * E + c], d = pos_[((size_t) y1 * S + x1) * E + c];
                        const float pe = hy4_ ? (1 - dy) * ((1 - dx) * a + dx * b) + dy * ((1 - dx) * cc + dx * d)
                                              : a * (1 - dx) * (1 - dy) + b * dx * (1 - dy) + cc * (1 - dx) * dy + d * dx * dy;
                        row[c] += bpatch_[c] + pe;
                    }
                }
            });
        }
    }
    if (tap) tap("embed", x.data(), x.size());

    // rotation tables per patch: 36 cos/sin pairs, rows in merge order
    std::vector<float> rc(hy4_ ? 0 : (size_t) n * 36), rs(hy4_ ? 0 : (size_t) n * 36);
    if (!hy4_) {
        const float ts = powf(10000.0f, -2.0f / 36);
        // M212: the table opt-in routes the cos/sin + position-coordinate table through the Blood
        // callback (ts from the stock powf, so the direct diff is purely the cos/sin accuracy)
        if (g_m212_table) {
            int trc = g_m212_table(n, gx, ts, rc.data(), rs.data());
            ++g_m212_table_calls;
            if (trc != 0 && g_m212_err == 0) g_m212_err = trc;
        } else {
            for (int t = 0; t < n; ++t) {
                const int g = t / 4, r = t % 4;
                const int py = (g / (gx / 2)) * 2 + r / 2, px = (g % (gx / 2)) * 2 + r % 2;
                float th = (float) py;
                for (int j = 0; j < 36; ++j) {
                    if (j == 18) th = (float) px;
                    rc[(size_t) t * 36 + j] = cosf(th);
                    rs[(size_t) t * 36 + j] = sinf(th);
                    th *= ts;
                }
            }
        }
    }
    const float kq = 1.0f / sqrtf((float) D);
    for (int l = 0; l < hp.layers; ++l) {
        const Layer& L = layers_[l];
        layer_norm(x.data(), L.ln1w, L.ln1b, h.data(), n, E, hp.eps, T);
        gemm_bf16w(h.data(), L.wqkv, qkv.data(), n, 3 * E, E, T, round_);
        // M239: the qkv broadcast bias add opt-in routes the qkv bias (r[i] += L.bqkv[i], the qkv
        // projection bias, per token, 3E channels) through the Blood callback (in-place on qkv); fires
        // per layer (27 per encode). The qkv gemm above + the q*k^T gemm stay stock
        if (g_m239_qkv_bias) {
            int brc = g_m239_qkv_bias(qkv.data(), L.bqkv, n, E);
            ++g_m239_qkv_bias_calls;
            if (brc != 0 && g_m212_err == 0) g_m212_err = brc;
        } else {
            parallel_for(T, n, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    float* r = &qkv[(size_t) t * 3 * E];
                    for (int i = 0; i < 3 * E; ++i) r[i] += L.bqkv[i];
                }
            });
        }
        // M212: the rotation opt-in routes the q/k 2D rotary through the Blood callback (the rotation
        // table rc/rs stays - stock or the M212 Blood table per the table opt-in)
        if (g_m212_rot && !hy4_) {
            int rrc = g_m212_rot(qkv.data(), rc.data(), rs.data(), qkv.data(), n, E, H, D);
            ++g_m212_rot_calls;
            if (rrc != 0 && g_m212_err == 0) g_m212_err = rrc;
        } else {
            parallel_for(T, n, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    float* r = &qkv[(size_t) t * 3 * E];
                    for (int part = 0; !hy4_ && part < 2; ++part)
                        for (int hd = 0; hd < H; ++hd) {
                            float* v = r + part * E + hd * D;
                            for (int j = 0; j < 36; ++j) {
                                const float c = rc[(size_t) t * 36 + j], s = rs[(size_t) t * 36 + j];
                                const float a = v[j], b = v[j + 36];
                                v[j] = a * c - b * s;
                                v[j + 36] = a * s + b * c;
                            }
                        }
                }
            });
        }
        attend_all(qkv.data(), n, E, H, kq, attk, attv, att.data(), T);
        gemm_bf16w(att.data(), L.wo, tmp.data(), n, E, E, T, round_);
        // M223: the residual add opt-in routes x += tmp + b (the attention residual, bo) through the
        // Blood callback (in-place on x); the wo gemm above stays stock
        if (g_m223_residual) {
            int rrc = g_m223_residual(x.data(), tmp.data(), L.bo, n, E);
            ++g_m223_residual_calls;
            if (rrc != 0 && g_m212_err == 0) g_m212_err = rrc;
        } else {
            parallel_for(T, n, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t)
                    for (int c = 0; c < E; ++c) x[(size_t) t * E + c] += tmp[(size_t) t * E + c] + L.bo[c];
            });
        }
        if (tap) tap("ffn_inp." + std::to_string(l), x.data(), x.size());
        layer_norm(x.data(), L.ln2w, L.ln2b, h.data(), n, E, hp.eps, T);
        gemm_bf16w(h.data(), L.wup, ffn.data(), n, F, E, T, round_);
        if (tap) {
            parallel_for(T, n, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t)
                    for (int c = 0; c < F; ++c) ffn[(size_t) t * F + c] += L.bup[c];
            });
            tap("ffn_up_b." + std::to_string(l), ffn.data(), ffn.size());
            parallel_for(T, n, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t)
                    for (int c = 0; c < F; ++c) ffn[(size_t) t * F + c] = f16_ ? gelu_f16(ffn[(size_t) t * F + c]) : gelu_exact(ffn[(size_t) t * F + c]);
            });
            tap("ffn_gelu." + std::to_string(l), ffn.data(), ffn.size());
        } else if (g_m202_gelu) {
            // M221: the gelu opt-in routes the whole-ffn gelu(x + bup) through the Blood callback
            int grc = g_m202_gelu(ffn.data(), L.bup, ffn.data(), n, F);
            ++g_m202_gelu_calls;
            if (grc != 0 && g_m212_err == 0) g_m212_err = grc;
        } else {
            parallel_for(T, n, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    float* row = &ffn[(size_t) t * F];
                    if (f16_) {
                        for (int c = 0; c < F; ++c) row[c] = gelu_f16(row[c] + L.bup[c]);
                    } else {
                        for (int c = 0; c < F; ++c) row[c] = gelu_exact(row[c] + L.bup[c]);
                    }
                }
            });
        }
        gemm_bf16w(ffn.data(), L.wdown, tmp.data(), n, E, F, T, round_);
        if (tap) tap("ffn_down." + std::to_string(l), tmp.data(), tmp.size());
        // M223: the residual add opt-in routes x += tmp + b (the ffn residual, bdown) through the
        // Blood callback (in-place on x); the wdown gemm above stays stock
        if (g_m223_residual) {
            int rrc = g_m223_residual(x.data(), tmp.data(), L.bdown, n, E);
            ++g_m223_residual_calls;
            if (rrc != 0 && g_m212_err == 0) g_m212_err = rrc;
        } else {
            parallel_for(T, n, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t)
                    for (int c = 0; c < E; ++c) x[(size_t) t * E + c] += tmp[(size_t) t * E + c] + L.bdown[c];
            });
        }
        if (tap) tap("layer_out." + std::to_string(l), x.data(), x.size());
    }
    if (hy4_) {
        parallel_for(T, n, [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t) {
                const float* xr = &x[(size_t) t * E];
                double sq = 0;
                for (int i = 0; i < E; ++i) sq += (double) xr[i] * xr[i];
                const float inv = 1.0f / sqrtf((float) (sq / E) + hp.eps);
                for (int i = 0; i < E; ++i) h[(size_t) t * E + i] = xr[i] * inv * postw_[i];
            }
        });
    } else {
        layer_norm(x.data(), postw_, postb_, h.data(), n, E, hp.eps, T);
    }
    if (tap) tap("post_ln", h.data(), h.size());
    const int m = n / 4, P = hp.proj;
    std::vector<float> mid((size_t) m * 4 * E);
    gemm_bf16w(h.data(), wm0_, mid.data(), m, 4 * E, 4 * E, T, round_);
    // M221: the gelu opt-in routes the merge gelu too (the same gelu_exact formula, v = mid + bm0;
    // the real encoder is hy4_=false, f16_=false -> gelu_exact). hy4_/f16_ use the other variants.
    if (g_m202_gelu && !hy4_ && !f16_) {
        int grc = g_m202_gelu(mid.data(), bm0_, mid.data(), m, 4 * E);
        ++g_m202_gelu_calls;
        if (grc != 0 && g_m212_err == 0) g_m212_err = grc;
    } else {
        parallel_for(T, m, [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t)
                for (int c = 0; c < 4 * E; ++c) {
                    const float v = mid[(size_t) t * 4 * E + c] + bm0_[c];
                    mid[(size_t) t * 4 * E + c] = hy4_ ? gelu_erf(v) : f16_ ? gelu_f16(v) : gelu_exact(v);
                }
        });
    }
    out.resize((size_t) m * P);
    gemm_bf16w(mid.data(), wm2_, out.data(), m, P, 4 * E, T, round_);
    // M223: the merge output bias opt-in routes out += bm2 (the final merge step's bias add) through
    // the Blood callback (in-place on out); the wm2 gemm above stays stock
    if (g_m223_merge) {
        int mrc = g_m223_merge(out.data(), bm2_, m, P);
        ++g_m223_merge_calls;
        if (mrc != 0 && g_m212_err == 0) g_m212_err = mrc;
    } else {
        parallel_for(T, m, [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t)
                for (int c = 0; c < P; ++c) out[(size_t) t * P + c] += bm2_[c];
        });
    }
    if (hy4_) {   // each line of gx / 2 merged rows is followed by the newline row
        const int ow = gx / 2, lines = m / ow;
        std::vector<float> lined((size_t) (m + lines) * P);
        for (int r = 0; r < lines; ++r) {
            std::memcpy(&lined[(size_t) r * (ow + 1) * P], &out[(size_t) r * ow * P], (size_t) ow * P * sizeof(float));
            std::memcpy(&lined[((size_t) r * (ow + 1) + ow) * P], newline_, (size_t) P * sizeof(float));
        }
        out.swap(lined);
    }
    if (tap) tap("out", out.data(), out.size());
    return true;
}

bool CpuEncoder::init_cls(const Mmproj& mp, std::string& err) {
    const Hparams& h = mp.hp();
    if (h.embd != 1024 || h.heads != 16 || h.patch != 20 || h.ffn != 4096 || h.merge != 2 || h.layers < 1 || h.proj <= 0) {
        err = "unexpected projector hyper-parameters";
        return false;
    }
    cls_ = true;
    const int64_t E = h.embd, F = h.ffn, PV = 3 * 20 * 20;
    auto f32 = [&](const std::string& n, int64_t e) { const auto* t = mp.need(n, 0, e, err); return t ? (const float*) t->data : nullptr; };
    auto b16 = [&](const std::string& n, int64_t e) { const auto* t = mp.need(n, 30, e, err); return t ? (const uint16_t*) t->data : nullptr; };
    const TensorRef* pt = mp.find("v.position_embd.weight");
    const int64_t rows = pt && pt->ne.size() == 2 && pt->ne[0] == E ? pt->ne[1] : 0;
    edge_ = (int) std::lround(std::sqrt((double) rows));
    if (edge_ < 2 || (int64_t) edge_ * edge_ != rows) { err = "the position table of the projector is not a square grid"; return false; }
    const float* wp = f32("v.patch_embd.weight", E * PV);   // [E][3][20][20]: channel, row, column, as patchify_padded's rows
    pos_ = f32("v.position_embd.weight", E * rows);
    const float *ce = f32("v.class_embd", E), *cp = f32("v.class_position_embd.weight", E);
    postw_ = f32("v.pre_ln.weight", E);
    postb_ = f32("v.pre_ln.bias", E);
    wm0_ = b16("mm.1.weight", 4 * E * 4 * E);
    wm2_ = b16("mm.2.weight", 4 * E * h.proj);
    if (!wp || !pos_ || !ce || !cp || !postw_ || !postb_ || !wm0_ || !wm2_) return false;
    wpatch_.assign(wp, wp + E * PV);
    cls_row_.resize((size_t) E);
    for (int64_t i = 0; i < E; ++i) cls_row_[(size_t) i] = ce[i] + cp[i];
    layers_.resize(h.layers);
    for (int l = 0; l < h.layers; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        Layer& L = layers_[l];
        L.ln1w = f32(p + "ln1.weight", E); L.ln1b = f32(p + "ln1.bias", E);
        L.ln2w = f32(p + "ln2.weight", E); L.ln2b = f32(p + "ln2.bias", E);
        L.ls1 = f32(p + "ls1.weight", E); L.ls2 = f32(p + "ls2.weight", E);
        own_w_.emplace_back((size_t) 3 * E * E);
        own_b_.emplace_back((size_t) 3 * E);
        static const char* const qkv[3] = {"attn_q", "attn_k", "attn_v"};
        for (int i = 0; i < 3; ++i) {
            const uint16_t* w = b16(p + qkv[i] + ".weight", E * E);
            const float* b = f32(p + qkv[i] + ".bias", E);
            if (!w || !b) return false;
            std::memcpy(&own_w_.back()[(size_t) i * E * E], w, (size_t) E * E * 2);
            std::memcpy(&own_b_.back()[(size_t) i * E], b, (size_t) E * 4);
        }
        L.wqkv = own_w_.back().data();
        L.bqkv = own_b_.back().data();
        L.wo = b16(p + "attn_out.weight", E * E); L.bo = f32(p + "attn_out.bias", E);
        L.wup = b16(p + "ffn_up.weight", F * E); L.bup = f32(p + "ffn_up.bias", F);
        L.wdown = b16(p + "ffn_down.weight", E * F); L.bdown = f32(p + "ffn_down.bias", E);
        if (!L.ln1w || !L.ln1b || !L.ln2w || !L.ln2b || !L.ls1 || !L.ls2 || !L.wo || !L.bo || !L.wup || !L.bup || !L.wdown || !L.bdown)
            return false;
    }
    return true;
}

bool CpuEncoder::encode_padded(const Image& img, std::vector<float>& out, const TapFn& tap) {
    if (mp_ == nullptr || !cls_ || img.w <= 0 || img.h <= 0 || img.rgb.size() != (size_t) img.w * img.h * 3) return false;
    const Hparams& hp = mp_->hp();
    const int E = hp.embd, F = hp.ffn, H = hp.heads, P = hp.patch, PV = 3 * P * P, S = edge_;
    Geometry g;
    g.patch = P;
    g.merge = hp.merge;
    const Size canvas = padded_canvas(img.w, img.h, g);
    if (canvas.w <= 0 || canvas.h <= 0 || canvas.w % (P * hp.merge) != 0 || canvas.h % (P * hp.merge) != 0) return false;
    const int gx = canvas.w / P, gy = canvas.h / P;
    if ((int64_t) gx * gy >= INT_MAX) return false;
    const int n = gx * gy, Tn = n + 1, m = n / 4;
    const int T = threads_;
    std::vector<float> rows;
    patchify_padded(img, g, hp.mean, hp.std, rows);
    if (round_)   // the device rounds its patch rows to bf16, as the reference casts its pixels
        for (float& v : rows) v = hy4::unbf16(hy4::bf16_of(v));
    std::vector<float> x((size_t) Tn * E), h((size_t) Tn * E), qkv((size_t) Tn * 3 * E), att((size_t) Tn * E),
        tmp((size_t) Tn * E), ffn((size_t) Tn * F), attk((size_t) Tn * E), attv((size_t) Tn * E);
    gemm_f32w(rows.data(), wpatch_.data(), x.data() + E, n, E, PV, T);
    std::memcpy(x.data(), cls_row_.data(), (size_t) E * sizeof(float));
    // the position table resampled to the grid: torch's bilinear taps, align_corners false, clamped to the table
    auto taps = [&](int size, int i, int& i0, int& i1, float& w0, float& w1) {
        const float src = ((float) i + 0.5f) * (float) S / (float) size - 0.5f;
        const float fl = std::floor(src);
        w0 = std::max(1.0f - std::fabs(src - fl), 0.0f);
        w1 = std::max(1.0f - std::fabs(src - fl - 1.0f), 0.0f);
        i0 = std::min(std::max((int) fl, 0), S - 1);
        i1 = std::min(std::max((int) fl + 1, 0), S - 1);
    };
    auto patch_at = [&](int t, int& py, int& px) {
        const int grp = t / 4, r = t % 4;
        py = (grp / (gx / 2)) * 2 + r / 2;
        px = (grp % (gx / 2)) * 2 + r % 2;
    };
    parallel_for(T, n, [&](int t0, int t1) {
        for (int t = t0; t < t1; ++t) {
            int py, px, x0, x1, y0, y1;
            float wx0, wx1, wy0, wy1;
            patch_at(t, py, px);
            taps(gx, px, x0, x1, wx0, wx1);
            taps(gy, py, y0, y1, wy0, wy1);
            const float w00 = wy0 * wx0, w01 = wy0 * wx1, w10 = wy1 * wx0, w11 = wy1 * wx1;
            float* row = &x[(size_t) (t + 1) * E];
            for (int c = 0; c < E; ++c)
                row[c] += pos_[((size_t) y0 * S + x0) * E + c] * w00 + pos_[((size_t) y0 * S + x1) * E + c] * w01 +
                          pos_[((size_t) y1 * S + x0) * E + c] * w10 + pos_[((size_t) y1 * S + x1) * E + c] * w11;
        }
    });
    if (tap) tap("embed", x.data(), x.size());
    layer_norm(x.data(), postw_, postb_, h.data(), Tn, E, hp.eps, T);
    x.swap(h);
    if (tap) tap("pre_ln", x.data(), x.size());
    // rotation of the interleaved pairs: 0..15 by the patch's column + 1, 16..31 by its row + 1; the class token at (0, 0)
    std::vector<float> rc((size_t) Tn * 32), rs((size_t) Tn * 32);
    for (int t = 0; t < Tn; ++t) {
        int py = -1, px = -1;
        if (t > 0) patch_at(t - 1, py, px);
        for (int j = 0; j < 32; ++j) {
            const float inv = 1.0f / powf(10000.0f, (float) (2 * (j % 16)) / 32.0f);
            const float th = (float) (j < 16 ? px + 1 : py + 1) * inv;
            rc[(size_t) t * 32 + j] = cosf(th);
            rs[(size_t) t * 32 + j] = sinf(th);
        }
    }
    const int D = E / H;
    const float kq = 1.0f / sqrtf((float) D);
    for (int l = 0; l < hp.layers; ++l) {
        const Layer& L = layers_[l];
        layer_norm(x.data(), L.ln1w, L.ln1b, h.data(), Tn, E, hp.eps, T);
        gemm_bf16w(h.data(), L.wqkv, qkv.data(), Tn, 3 * E, E, T, round_);
        parallel_for(T, Tn, [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t) {
                float* r = &qkv[(size_t) t * 3 * E];
                for (int i = 0; i < 3 * E; ++i) r[i] += L.bqkv[i];
                for (int part = 0; part < 2; ++part)
                    for (int hd = 0; hd < H; ++hd) {
                        float* v = r + part * E + hd * D;
                        for (int j = 0; j < 32; ++j) {
                            const float c = rc[(size_t) t * 32 + j], sn = rs[(size_t) t * 32 + j];
                            const float a = v[2 * j], b = v[2 * j + 1];
                            v[2 * j] = a * c - b * sn;
                            v[2 * j + 1] = b * c + a * sn;
                        }
                    }
            }
        });
        attend_all(qkv.data(), Tn, E, H, kq, attk, attv, att.data(), T);
        gemm_bf16w(att.data(), L.wo, tmp.data(), Tn, E, E, T, round_);
        parallel_for(T, Tn, [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t)
                for (int c = 0; c < E; ++c) x[(size_t) t * E + c] += L.ls1[c] * (tmp[(size_t) t * E + c] + L.bo[c]);
        });
        if (tap) tap("ffn_inp." + std::to_string(l), x.data(), x.size());
        layer_norm(x.data(), L.ln2w, L.ln2b, h.data(), Tn, E, hp.eps, T);
        gemm_bf16w(h.data(), L.wup, ffn.data(), Tn, F, E, T, round_);
        parallel_for(T, Tn, [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t)
                for (int c = 0; c < F; ++c) ffn[(size_t) t * F + c] = gelu_erf(ffn[(size_t) t * F + c] + L.bup[c]);
        });
        gemm_bf16w(ffn.data(), L.wdown, tmp.data(), Tn, E, F, T, round_);
        parallel_for(T, Tn, [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t)
                for (int c = 0; c < E; ++c) x[(size_t) t * E + c] += L.ls2[c] * (tmp[(size_t) t * E + c] + L.bdown[c]);
        });
        if (tap) tap("layer_out." + std::to_string(l), x.data(), x.size());
    }
    // a cell's four patch rows follow each other: rows 1.. of the sequence are the merge products' [m][4E] input
    const int Pj = hp.proj;
    std::vector<float> mid((size_t) m * 4 * E);
    gemm_bf16w(x.data() + E, wm0_, mid.data(), m, 4 * E, 4 * E, T, round_);
    parallel_for(T, m, [&](int t0, int t1) {
        for (size_t i = (size_t) t0 * 4 * E; i < (size_t) t1 * 4 * E; ++i) mid[i] = gelu_erf(mid[i]);
    });
    out.resize((size_t) m * Pj);
    gemm_bf16w(mid.data(), wm2_, out.data(), m, Pj, 4 * E, T, round_);
    if (tap) tap("out", out.data(), out.size());
    return true;
}

}  // namespace basalt::vision
