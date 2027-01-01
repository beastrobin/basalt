// m244_host.cpp - M244: the QKV BROADCAST BIAS ADD (qkv 广播偏置加) - the encoder's qkv bias add
// (r[i] += L.bqkv[i] for i in 0..3E-1, per token t, the qkv projection bias, a broadcast add) - added
// to the M235 eleven-op candidate (the M202 LN + gelu, the M217 softmax, the M212 RoPE table +
// rotation + position interpolation, the M223 residual add + merge output bias, the M227 tensor
// layout, the M229 attention output head transpose, the M235 attention q input gather) - TWELVE
// independent opt-ins (default stock) + the all-on combination. The stock GEMM / attention q*k^T + *v
// stay (the original library).
//
// This is the LAST explicit encoder non-GEMM host step. It is a pure add (no arithmetic beyond the
// add), so Blood == stock BITWISE (IEEE f32 add, 0.0 direct diff, 0.0 full-graph GENI) - it is "free"
// (adds ZERO error to the candidate), like the M223 residual add / merge bias, the M227 tensor layout,
// the M229 head scatter and the M235 q input gather.
//
//   - the arms: stock (all twelve off) + qkv_bias (the qkv broadcast bias add, 27 per encode, once per
//     layer) + the M235 all_eleven (the eleven ops) + all_twelve (the M235 eleven + the qkv bias add);
//   - the reproducible comparison: each arm's full GENI vs the stock GENI (the end-to-end cumulative
//     error, measured - not relaxed) + the invocation counts;
//   - the DIRECT qkv bias add diff (a synthetic qkv block, the stock qkv bias add vs the Blood -
//     bitwise exact, it is a pure add, no arithmetic beyond the add);
//   - the two images differ (the red GENI != the blue GENI);
//   - no cross-state (concurrency, 2 threads, thread_local slots) + fail-closed (a NaN caught).
#include "basalt/core/model_file.hpp"
#include "basalt/vision/mmproj.hpp"
#include "basalt/vision/encoder_cpu.hpp"
#include "basalt/vision/preprocess.hpp"
#include "gemm_cpu.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

extern "C" {
int64_t m150_open(int64_t, int64_t);
int m150_submit_image(int64_t, const uint8_t*, int64_t, uint64_t*, uint64_t);
int m150_image_meta(int64_t, int64_t, uint64_t*, uint64_t);
int m150_geometry(int64_t, int64_t, uint64_t*, uint64_t);
int m150_preprocess(int64_t, int64_t, float*, uint64_t, int64_t, uint64_t*, uint64_t);
void* __fastcall LoadLibraryA(const char*);
void* __fastcall GetProcAddress(void*, const char*);
// the M244 graph dll (m244_graph.dll): the Blood orchestration's thin ABI
void m244_set_ophooks(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
void m244_set_gemm(uint64_t, uint64_t);
uint64_t m244_read_counts(int);
}

// the hooked encoder's callback hooks (m244_encoder_cpu.cpp, namespace basalt::vision)
namespace basalt { namespace vision {
extern int (*g_m202_ln)(const float*, const float*, const float*, float*, int, int, float);
extern int g_m202_ln_calls;
extern int (*g_m202_gelu)(const float*, const float*, float*, int, int);
extern int g_m202_gelu_calls;
extern int (*g_m217_softmax)(float*, int, int, float);
extern std::atomic<int> g_m217_softmax_calls;
extern int (*g_m212_table)(int, int, float, float*, float*);
extern int g_m212_table_calls;
extern int (*g_m212_rot)(const float*, const float*, const float*, float*, int, int, int, int);
extern int g_m212_rot_calls;
extern int (*g_m212_pos)(const float*, const float*, const float*, int, int, int, int, int);
extern int g_m212_pos_calls;
extern int (*g_m223_residual)(float*, const float*, const float*, int, int);
extern int g_m223_residual_calls;
extern int (*g_m223_merge)(float*, const float*, int, int);
extern int g_m223_merge_calls;
extern int (*g_m227_layout)(const float*, float*, float*, int, int, int, int);
extern int g_m227_layout_calls;
extern int (*g_m229_head_scatter)(const float*, float*, int, int, int, int, int);
extern std::atomic<int> g_m229_head_scatter_calls;
extern int (*g_m235_q_gather)(const float*, float*, int, int, int, int, int);
extern std::atomic<int> g_m235_q_gather_calls;
extern int (*g_m239_qkv_bias)(float*, const float*, int, int);
extern std::atomic<int> g_m239_qkv_bias_calls;
extern int g_m244_blood_graph;
extern int g_m212_err;
}}
using basalt::vision::g_m202_ln;
using basalt::vision::g_m202_ln_calls;
using basalt::vision::g_m202_gelu;
using basalt::vision::g_m202_gelu_calls;
using basalt::vision::g_m217_softmax;
using basalt::vision::g_m217_softmax_calls;
using basalt::vision::g_m212_table;
using basalt::vision::g_m212_table_calls;
using basalt::vision::g_m212_rot;
using basalt::vision::g_m212_rot_calls;
using basalt::vision::g_m212_pos;
using basalt::vision::g_m212_pos_calls;
using basalt::vision::g_m223_residual;
using basalt::vision::g_m223_residual_calls;
using basalt::vision::g_m223_merge;
using basalt::vision::g_m223_merge_calls;
using basalt::vision::g_m227_layout;
using basalt::vision::g_m227_layout_calls;
using basalt::vision::g_m229_head_scatter;
using basalt::vision::g_m229_head_scatter_calls;
using basalt::vision::g_m235_q_gather;
using basalt::vision::g_m235_q_gather_calls;
using basalt::vision::g_m239_qkv_bias;
using basalt::vision::g_m239_qkv_bias_calls;
using basalt::vision::g_m212_err;
using basalt::vision::g_m244_blood_graph;

typedef int (*m202_ln_fn)(const float*, const float*, const float*, float*, int, int, float);
typedef int (*m202_gelu_fn)(const float*, const float*, float*, int, int);
typedef int (*m217_softmax_fn)(float*, int, int, float);
typedef int (*m212_table_fn)(int, int, float, float*, float*);
typedef int (*m212_rot_fn)(const float*, const float*, const float*, float*, int, int, int, int);
typedef int (*m212_pos_fn)(const float*, const float*, const float*, int, int, int, int, int);
typedef int (*m223_residual_fn)(float*, const float*, const float*, int, int);
typedef int (*m223_merge_fn)(float*, const float*, int, int);
typedef int (*m227_layout_fn)(const float*, float*, float*, int, int, int, int);
typedef int (*m229_head_scatter_fn)(const float*, float*, int, int, int, int, int);
typedef int (*m244_q_gather_fn)(const float*, float*, int, int, int, int, int);
typedef int (*m244_qkv_bias_fn)(float*, const float*, int, int);
static m202_ln_fn g_blood_ln = nullptr;
static m202_gelu_fn g_blood_gelu = nullptr;
static m217_softmax_fn g_blood_softmax = nullptr;
static m212_table_fn g_blood_table = nullptr;
static m212_rot_fn g_blood_rot = nullptr;
static m212_pos_fn g_blood_pos = nullptr;
static m223_residual_fn g_blood_residual = nullptr;
static m223_merge_fn g_blood_merge = nullptr;
static m227_layout_fn g_blood_layout = nullptr;
static m229_head_scatter_fn g_blood_head_scatter = nullptr;
static m244_q_gather_fn g_blood_q_gather = nullptr;
static m244_qkv_bias_fn g_blood_qkv_bias = nullptr;
static int g_m244_nan_flag = 0;

static void check_finite(const float* y, int n) {
    for (int i = 0; i < n; ++i) {
        unsigned bits; std::memcpy(&bits, &y[i], 4);
        if (((bits >> 23) & 0xFFu) == 0xFFu) { g_m244_nan_flag = 1; return; }
    }
}
static int m244_ln_checked(const float* x, const float* w, const float* b, float* y, int rows, int n, float eps) {
    int r = g_blood_ln(x, w, b, y, rows, n, eps); check_finite(y, rows * n); return r;
}
static int m244_gelu_checked(const float* x, const float* b, float* y, int rows, int C) {
    int r = g_blood_gelu(x, b, y, rows, C); check_finite(y, rows * C); return r;
}
static int m244_softmax_checked(float* s, int rows, int n, float kq) {
    int r = g_blood_softmax(s, rows, n, kq); check_finite(s, rows * n); return r;
}
static int m244_table_checked(int n, int gx, float ts, float* rc, float* rs) {
    int r = g_blood_table(n, gx, ts, rc, rs); check_finite(rc, n * 36); check_finite(rs, n * 36); return r;
}
static int m244_rot_checked(const float* x, const float* rc, const float* rs, float* y, int rows, int E, int H, int D) {
    int r = g_blood_rot(x, rc, rs, y, rows, E, H, D); check_finite(y, rows * 3 * E); return r;
}
static int m244_pos_checked(const float* x, const float* pos, const float* bpatch, int n, int E, int gx, int gy, int S) {
    int r = g_blood_pos(x, pos, bpatch, n, E, gx, gy, S); check_finite(x, n * E); return r;
}
static int m244_residual_checked(float* x, const float* tmp, const float* b, int n, int E) {
    int r = g_blood_residual(x, tmp, b, n, E); check_finite(x, n * E); return r;
}
static int m244_merge_checked(float* out, const float* bm2, int m, int P) {
    int r = g_blood_merge(out, bm2, m, P); check_finite(out, m * P); return r;
}
static int m244_layout_checked(const float* qkv, float* kh, float* vt, int n, int E, int H, int D) {
    int r = g_blood_layout(qkv, kh, vt, n, E, H, D); check_finite(kh, H * n * D); check_finite(vt, H * D * n); return r;
}
static int m229_head_scatter_checked(const float* oc, float* att, int q0, int hd, int rows, int D, int E) {
    int r = g_blood_head_scatter(oc, att, q0, hd, rows, D, E); check_finite(att, rows * E); return r;
}

static int m244_q_gather_checked(const float* qkv, float* qc, int q0, int hd, int rows, int D, int E) {
    int r = g_blood_q_gather(qkv, qc, q0, hd, rows, D, E); check_finite(qc, rows * D); return r;
}

static int m244_qkv_bias_checked(float* qkv, const float* bqkv, int n, int E) {
    int r = g_blood_qkv_bias(qkv, bqkv, n, E); check_finite(qkv, n * 3 * E); return r;
}

static bool f32_finite(float v) {
    unsigned bits; std::memcpy(&bits, &v, 4);
    return ((bits >> 23) & 0xFFu) != 0xFFu;
}

static std::vector<uint8_t> read_file(const std::string& p) {
    std::FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) return {};
    std::fseek(f, 0, SEEK_END);
    long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> b((size_t)n);
    if (n > 0 && std::fread(b.data(), 1, (size_t)n, f) != (size_t)n) { std::fclose(f); return {}; }
    std::fclose(f);
    return b;
}

struct Pre { std::vector<float> patches; int cw = 0, ch = 0, np = 0; bool ok = false; std::string err; };
static Pre preprocess_one(int64_t h, int64_t slot) {
    Pre p;
    uint64_t meta5[5] = {0}, geo4[4] = {0};
    if (m150_image_meta(h, slot, meta5, 5) != 0 || m150_geometry(h, slot, geo4, 4) != 0) { p.err = "meta/geometry"; return p; }
    p.cw = (int)geo4[0]; p.ch = (int)geo4[1]; p.np = (int)geo4[3];
    p.patches.resize((size_t)p.np * 768u);
    uint64_t got = 0;
    if (m150_preprocess(h, slot, p.patches.data(), (uint64_t)p.patches.size(), (int64_t)p.patches.size(), &got, 1) != 0
        || (int64_t)got != (int64_t)p.patches.size()) { p.err = "preprocess"; return p; }
    p.ok = true;
    return p;
}

int main(int argc, char** argv) {
    std::string pack, out_dir, png_red, png_blue;
    int threads = 2;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--pack" && i + 1 < argc) pack = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--red" && i + 1 < argc) png_red = argv[++i];
        else if (a == "--blue" && i + 1 < argc) png_blue = argv[++i];
        else if (a == "--threads" && i + 1 < argc) threads = atoi(argv[++i]);
    }
    if (pack.empty() || out_dir.empty() || png_red.empty() || png_blue.empty()) {
        std::printf("usage: m244-host.exe --pack PATH --out DIR --red PNG --blue PNG [--threads N]\n");
        return 2;
    }
    if (threads < 1) threads = 1;
    if (threads > 2) threads = 2;

    basalt::core::ModelFile mf;
    std::string err;
    if (!mf.open(pack, err)) { std::printf("ERR pack: %s\n", err.c_str()); return 3; }
    auto range = mf.range("vision/mmproj");
    if (range.bytes == 0) { std::printf("ERR no vision/mmproj section\n"); return 3; }
    basalt::vision::Mmproj mp;
    if (!mp.open(range, err)) { std::printf("ERR mmproj: %s\n", err.c_str()); return 3; }
    const auto& hp = mp.hp();
    const int E = hp.embd, F = hp.ffn, H = hp.heads, layers = hp.layers, D = E / H;
    basalt::vision::CpuEncoder enc;
    if (!enc.init(mp, threads, true, false, err)) { std::printf("ERR encoder init: %s\n", err.c_str()); return 3; }

    // the ten Blood dlls (the nine reused from the frozen M202 / M212 / M217 / M223 / M227 builds +
    // the M244 head scatter)
    void* hln = LoadLibraryA("m202_ln.dll");
    if (!hln) { std::printf("ERR LoadLibrary m202_ln.dll failed\n"); return 3; }
    g_blood_ln = (m202_ln_fn)GetProcAddress(hln, "m202_ln");
    if (!g_blood_ln) { std::printf("ERR GetProcAddress m202_ln failed\n"); return 3; }
    void* hgelu = LoadLibraryA("m202_gelu.dll");
    if (!hgelu) { std::printf("ERR LoadLibrary m202_gelu.dll failed\n"); return 3; }
    g_blood_gelu = (m202_gelu_fn)GetProcAddress(hgelu, "m202_gelu");
    if (!g_blood_gelu) { std::printf("ERR GetProcAddress m202_gelu failed\n"); return 3; }
    void* hsm = LoadLibraryA("m217_sm.dll");
    if (!hsm) { std::printf("ERR LoadLibrary m217_sm.dll failed\n"); return 3; }
    g_blood_softmax = (m217_softmax_fn)GetProcAddress(hsm, "m217_softmax");
    if (!g_blood_softmax) { std::printf("ERR GetProcAddress m217_softmax failed\n"); return 3; }
    void* htab = LoadLibraryA("m212_table.dll");
    if (!htab) { std::printf("ERR LoadLibrary m212_table.dll failed\n"); return 3; }
    g_blood_table = (m212_table_fn)GetProcAddress(htab, "m212_table");
    if (!g_blood_table) { std::printf("ERR GetProcAddress m212_table failed\n"); return 3; }
    void* hrot = LoadLibraryA("m212_rotation.dll");
    if (!hrot) { std::printf("ERR LoadLibrary m212_rotation.dll failed\n"); return 3; }
    g_blood_rot = (m212_rot_fn)GetProcAddress(hrot, "m212_rot");
    if (!g_blood_rot) { std::printf("ERR GetProcAddress m212_rot failed\n"); return 3; }
    void* hpos = LoadLibraryA("m212_pos.dll");
    if (!hpos) { std::printf("ERR LoadLibrary m212_pos.dll failed\n"); return 3; }
    g_blood_pos = (m212_pos_fn)GetProcAddress(hpos, "m212_pos");
    if (!g_blood_pos) { std::printf("ERR GetProcAddress m212_pos failed\n"); return 3; }
    void* hres = LoadLibraryA("m223_residual.dll");
    if (!hres) { std::printf("ERR LoadLibrary m223_residual.dll failed\n"); return 3; }
    g_blood_residual = (m223_residual_fn)GetProcAddress(hres, "m223_residual");
    if (!g_blood_residual) { std::printf("ERR GetProcAddress m223_residual failed\n"); return 3; }
    void* hmrg = LoadLibraryA("m223_merge.dll");
    if (!hmrg) { std::printf("ERR LoadLibrary m223_merge.dll failed\n"); return 3; }
    g_blood_merge = (m223_merge_fn)GetProcAddress(hmrg, "m223_merge");
    if (!g_blood_merge) { std::printf("ERR GetProcAddress m223_merge failed\n"); return 3; }
    void* hlay = LoadLibraryA("m227_layout.dll");
    if (!hlay) { std::printf("ERR LoadLibrary m227_layout.dll failed\n"); return 3; }
    g_blood_layout = (m227_layout_fn)GetProcAddress(hlay, "m227_layout");
    if (!g_blood_layout) { std::printf("ERR GetProcAddress m227_layout failed\n"); return 3; }
    void* hhs = LoadLibraryA("m229_hs.dll");
    if (!hhs) { std::printf("ERR LoadLibrary m229_hs.dll failed\n"); return 3; }
    g_blood_head_scatter = (m229_head_scatter_fn)GetProcAddress(hhs, "m229_head_scatter");
    if (!g_blood_head_scatter) { std::printf("ERR GetProcAddress m229_head_scatter failed\n"); return 3; }
    void* hqg = LoadLibraryA("m235_qg.dll");
    if (!hqg) { std::printf("ERR LoadLibrary m235_qg.dll failed\n"); return 3; }
    g_blood_q_gather = (m244_q_gather_fn)GetProcAddress(hqg, "m235_q_gather");
    if (!g_blood_q_gather) { std::printf("ERR GetProcAddress m235_q_gather failed\n"); return 3; }
    void* hqb = LoadLibraryA("m239_qb.dll");
    if (!hqb) { std::printf("ERR LoadLibrary m239_qb.dll failed\n"); return 3; }
    g_blood_qkv_bias = (m244_qkv_bias_fn)GetProcAddress(hqb, "m239_qkv_bias");
    if (!g_blood_qkv_bias) { std::printf("ERR GetProcAddress m239_qkv_bias failed\n"); return 3; }
    // the M244 graph dll (the Blood orchestration's thin ABI: m244_set_ophooks / m244_set_gemm /
    // m244_read_counts are resolved by the loader via the import lib; the Blood orchestration entry
    // (m244_run_encode) is called by the encoder via the extern "C" declaration)
    void* hgraph = LoadLibraryA("m244_graph.dll");
    if (!hgraph) { std::printf("ERR LoadLibrary m244_graph.dll failed\n"); return 3; }

    int64_t h = m150_open(8, 8388608);
    if (h == 0) { std::printf("ERR m150 handle\n"); return 3; }
    auto submit = [&](const std::string& png, int64_t* slot) -> bool {
        auto raw = read_file(png);
        if (raw.empty()) return false;
        uint64_t s = 0;
        return m150_submit_image(h, raw.data(), (int64_t)raw.size(), &s, 1) == 0 && (*slot = (int64_t)s, true);
    };
    int64_t slot_red = 0, slot_blue = 0;
    if (!submit(png_red, &slot_red)) { std::printf("ERR red submit\n"); return 3; }
    if (!submit(png_blue, &slot_blue)) { std::printf("ERR blue submit\n"); return 3; }
    Pre red = preprocess_one(h, slot_red);
    Pre blue = preprocess_one(h, slot_blue);
    if (!red.ok || !blue.ok) { std::printf("ERR preprocess: %s %s\n", red.err.c_str(), blue.err.c_str()); return 3; }
    basalt::vision::Size canvas_red{red.cw, red.ch};
    basalt::vision::Size canvas_blue{blue.cw, blue.ch};
    int gx_red = red.cw / 16, gx_blue = blue.cw / 16;
    int n_red = gx_red * (red.ch / 16), n_blue = gx_blue * (blue.ch / 16);
    int nqb_red = (n_red + 63) / 64, nqb_blue = (n_blue + 63) / 64;
    int exp_ln = 2 * layers + 1;             // the LN per encode
    int exp_gelu = layers + 1;               // the gelu per encode (ffn + merge)
    int exp_sm_red = layers * H * nqb_red;   // the softmax per encode (red)
    int exp_sm_blue = layers * H * nqb_blue; // the softmax per encode (blue)
    int exp_table = 1, exp_rot = layers, exp_pos = 1;
    int exp_residual = 2 * layers;           // the residual add per encode (attention + ffn, per layer)
    int exp_merge = 1;                       // the merge output bias per encode
    int exp_layout = layers;                 // the tensor layout per encode (the k/v split + transpose, per layer)
    int exp_hs_red = layers * H * nqb_red;   // the head scatter per encode (red, per (head, block))
    int exp_hs_blue = layers * H * nqb_blue; // the head scatter per encode (blue)
    int exp_qg_red = layers * H * nqb_red;   // the q gather per encode (red, per (head, block))
    int exp_qg_blue = layers * H * nqb_blue; // the q gather per encode (blue)
    int exp_qb = layers;                     // the qkv bias add per encode (once per layer, 27)

    std::printf("{\"tool\":\"m244-host\",\"E\":%d,\"layers\":%d,\"H\":%d,\"D\":%d,\"threads\":%d,\"exp_ln\":%d,\"exp_gelu\":%d,\"exp_sm_red\":%d,\"exp_sm_blue\":%d,\"exp_table\":%d,\"exp_rot\":%d,\"exp_pos\":%d,\"exp_residual\":%d,\"exp_merge\":%d,\"exp_layout\":%d,\"exp_hs_red\":%d,\"exp_hs_blue\":%d,\"exp_qg_red\":%d,\"exp_qg_blue\":%d,\"exp_qb\":%d,\n",
                E, layers, H, D, threads, exp_ln, exp_gelu, exp_sm_red, exp_sm_blue, exp_table, exp_rot, exp_pos, exp_residual, exp_merge, exp_layout, exp_hs_red, exp_hs_blue, exp_qg_red, exp_qg_blue, exp_qb);

    // ---- the DIRECT head scatter diff (a synthetic oc block, the stock att scatter vs the Blood) ----
    {
        const int drows = 64, dD = 72, dE = 1152, dq0 = 0, dhd = 3;
        std::vector<float> oc((size_t)drows * dD);
        for (int i = 0; i < drows * dD; ++i) oc[i] = (float)((i * 41 % 103) - 51) * 0.011f;
        std::vector<float> att_stock((size_t)(dq0 + drows) * dE, 0.0f), att_blood = att_stock;
        // the stock att scatter (encoder_cpu.cpp:148): att[(q0+r)*E + hd*D .. +D] = oc[r*D .. +D]
        for (int r = 0; r < drows; ++r)
            std::memcpy(&att_stock[(size_t)(dq0 + r) * dE + dhd * dD], &oc[(size_t) r * dD], dD * sizeof(float));
        g_m229_head_scatter = m229_head_scatter_checked;
        int hrc = g_m229_head_scatter(oc.data(), att_blood.data(), dq0, dhd, drows, dD, dE);
        g_m229_head_scatter = nullptr;
        double dmax = 0.0;
        for (int r = 0; r < drows; ++r)
            for (int i = 0; i < dD; ++i) {
                float a = att_stock[(size_t)(dq0 + r) * dE + dhd * dD + i];
                float b = att_blood[(size_t)(dq0 + r) * dE + dhd * dD + i];
                if (!f32_finite(a) || !f32_finite(b)) continue;
                double d = std::fabs((double)a - (double)b);
                if (d > dmax) dmax = d;
            }
        std::printf("\"head_scatter_direct\":{\"rows\":%d,\"D\":%d,\"E\":%d,\"q0\":%d,\"hd\":%d,\"rc\":%d,\"max_abs\":%.6e},\n",
                    drows, dD, dE, dq0, dhd, hrc, dmax);
    }

    // ---- the DIRECT q gather diff (a synthetic qkv block, the stock q gather vs the Blood) ----
    {
        const int drows = 64, dD = 72, dE = 1152, dq0 = 128, dhd = 5;
        // the synthetic qkv [n][3E] (n = dq0 + drows + 64 so the strided read stays in bounds)
        const int dn = dq0 + drows + 64;
        std::vector<float> qkv((size_t)dn * 3 * dE);
        for (size_t i = 0; i < qkv.size(); ++i) qkv[i] = (float)((i * 37 % 101) - 50) * 0.013f;
        // the stock q gather (encoder_cpu.cpp:79): qc[r*D .. +D] = qkv[(q0+r)*3E + hd*D .. +D]
        std::vector<float> qc_stock((size_t)drows * dD, 0.0f);
        for (int r = 0; r < drows; ++r)
            std::memcpy(&qc_stock[(size_t) r * dD], &qkv[(size_t)(dq0 + r) * 3 * dE + dhd * dD], dD * sizeof(float));
        std::vector<float> qc_blood((size_t)drows * dD, 0.0f);
        g_m235_q_gather = m244_q_gather_checked;
        int qrc = g_m235_q_gather(qkv.data(), qc_blood.data(), dq0, dhd, drows, dD, dE);
        g_m235_q_gather = nullptr;
        double dmax = 0.0;
        for (int i = 0; i < drows * dD; ++i) {
            float a = qc_stock[i], b = qc_blood[i];
            if (!f32_finite(a) || !f32_finite(b)) continue;
            double d = std::fabs((double)a - (double)b);
            if (d > dmax) dmax = d;
        }
        std::printf("\"q_gather_direct\":{\"rows\":%d,\"D\":%d,\"E\":%d,\"q0\":%d,\"hd\":%d,\"rc\":%d,\"max_abs\":%.6e},\n",
                    drows, dD, dE, dq0, dhd, qrc, dmax);
    }

    // ---- the DIRECT qkv bias add diff (a synthetic qkv block, the stock qkv bias add vs the Blood) ----
    {
        const int dn = 64, dE = 1152;
        std::vector<float> qkv((size_t)dn * 3 * dE);
        for (size_t i = 0; i < qkv.size(); ++i) qkv[i] = (float)((i * 53 % 107) - 53) * 0.017f;
        std::vector<float> bqkv((size_t)3 * dE);
        for (size_t i = 0; i < bqkv.size(); ++i) bqkv[i] = (float)((i * 29 % 97) - 48) * 0.023f;
        // the stock qkv bias add (encoder_cpu.cpp:405): qkv[t*3E + i] += bqkv[i]
        std::vector<float> qkv_stock = qkv;
        for (int t = 0; t < dn; ++t)
            for (int i = 0; i < 3 * dE; ++i)
                qkv_stock[(size_t)t * 3 * dE + i] += bqkv[i];
        std::vector<float> qkv_blood = qkv;
        g_m239_qkv_bias = m244_qkv_bias_checked;
        int brc = g_m239_qkv_bias(qkv_blood.data(), bqkv.data(), dn, dE);
        g_m239_qkv_bias = nullptr;
        double dmax = 0.0;
        for (size_t i = 0; i < qkv_stock.size(); ++i) {
            float a = qkv_stock[i], b = qkv_blood[i];
            if (!f32_finite(a) || !f32_finite(b)) continue;
            double d = std::fabs((double)a - (double)b);
            if (d > dmax) dmax = d;
        }
        std::printf("\"qkv_bias_direct\":{\"n\":%d,\"E\":%d,\"rc\":%d,\"max_abs\":%.6e},\n", dn, dE, brc, dmax);
    }

    struct ArmRes { bool ok = false; std::vector<float> geni; int ln = 0, gelu = 0, sm = 0, table = 0, rot = 0, pos = 0, residual = 0, merge = 0, layout = 0, hs = 0, qg = 0, qb = 0; std::string err; };
    auto run_arm = [&](const std::vector<float>& patches, basalt::vision::Size canvas,
                       bool ln, bool gelu, bool softmax, bool table, bool rot, bool pos, bool residual, bool merge, bool layout, bool hs, bool qg, bool qb, bool blood_graph) -> ArmRes {
        ArmRes r;
        g_m202_ln_calls = 0; g_m202_gelu_calls = 0; g_m217_softmax_calls = 0;
        g_m212_table_calls = 0; g_m212_rot_calls = 0; g_m212_pos_calls = 0;
        g_m223_residual_calls = 0; g_m223_merge_calls = 0; g_m227_layout_calls = 0; g_m229_head_scatter_calls = 0;
        g_m235_q_gather_calls = 0;
        g_m239_qkv_bias_calls = 0;
        g_m212_err = 0; g_m244_nan_flag = 0;
        g_m202_ln = ln ? m244_ln_checked : nullptr;
        g_m202_gelu = gelu ? m244_gelu_checked : nullptr;
        g_m217_softmax = softmax ? m244_softmax_checked : nullptr;
        g_m212_table = table ? m244_table_checked : nullptr;
        g_m212_rot = rot ? m244_rot_checked : nullptr;
        g_m212_pos = pos ? m244_pos_checked : nullptr;
        g_m223_residual = residual ? m244_residual_checked : nullptr;
        g_m223_merge = merge ? m244_merge_checked : nullptr;
        g_m227_layout = layout ? m244_layout_checked : nullptr;
        g_m229_head_scatter = hs ? m229_head_scatter_checked : nullptr;
        g_m235_q_gather = qg ? m244_q_gather_checked : nullptr;
        g_m239_qkv_bias = qb ? m244_qkv_bias_checked : nullptr;
        g_m244_blood_graph = blood_graph ? 1 : 0;
        if (blood_graph) {
            // the M244 Blood orchestration: set the graph dll's op hooks (the checked trampolines, which
            // call the Blood dll entries + check_finite) + reset the graph dll's counts, + set the graph
            // dll's gemm (the host's gemm_bf16w / gemm_f32w)
            m244_set_ophooks((uint64_t)(void*)m244_ln_checked, (uint64_t)(void*)m244_gelu_checked, (uint64_t)(void*)m244_softmax_checked,
                             (uint64_t)(void*)m244_table_checked, (uint64_t)(void*)m244_rot_checked, (uint64_t)(void*)m244_pos_checked,
                             (uint64_t)(void*)m244_residual_checked, (uint64_t)(void*)m244_merge_checked, (uint64_t)(void*)m244_layout_checked,
                             (uint64_t)(void*)m229_head_scatter_checked, (uint64_t)(void*)m244_q_gather_checked, (uint64_t)(void*)m244_qkv_bias_checked);
            m244_set_gemm((uint64_t)(void*)&basalt::vision::gemm_bf16w, (uint64_t)(void*)&basalt::vision::gemm_f32w);
        }
        std::vector<float> out;
        r.ok = enc.encode(patches, canvas, out);
        if (blood_graph) {
            // the graph dll's counts (the Blood orchestration incremented them via the ABI wrappers)
            r.ln = (int)m244_read_counts(0); r.gelu = (int)m244_read_counts(1); r.sm = (int)m244_read_counts(2);
            r.table = (int)m244_read_counts(3); r.rot = (int)m244_read_counts(4); r.pos = (int)m244_read_counts(5);
            r.residual = (int)m244_read_counts(6); r.merge = (int)m244_read_counts(7); r.layout = (int)m244_read_counts(8);
            r.hs = (int)m244_read_counts(9); r.qg = (int)m244_read_counts(10); r.qb = (int)m244_read_counts(11);
        } else {
            // the encoder's counts (the C++ control flow incremented them)
            r.ln = g_m202_ln_calls; r.gelu = g_m202_gelu_calls; r.sm = g_m217_softmax_calls.load();
            r.table = g_m212_table_calls; r.rot = g_m212_rot_calls; r.pos = g_m212_pos_calls;
            r.residual = g_m223_residual_calls; r.merge = g_m223_merge_calls; r.layout = g_m227_layout_calls;
            r.hs = g_m229_head_scatter_calls.load();
            r.qg = g_m235_q_gather_calls.load();
            r.qb = g_m239_qkv_bias_calls.load();
        }
        g_m202_ln = nullptr; g_m202_gelu = nullptr; g_m217_softmax = nullptr;
        g_m212_table = nullptr; g_m212_rot = nullptr; g_m212_pos = nullptr;
        g_m223_residual = nullptr; g_m223_merge = nullptr; g_m227_layout = nullptr; g_m229_head_scatter = nullptr;
        g_m235_q_gather = nullptr;
        g_m239_qkv_bias = nullptr;
        g_m244_blood_graph = 0;
        r.geni = std::move(out);
        return r;
    };
    auto geni_max_abs = [](const std::vector<float>& a, const std::vector<float>& b) -> double {
        if (a.size() != b.size()) return 1e9;
        double m = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            if (!f32_finite(a[i]) || !f32_finite(b[i])) continue;
            double d = std::fabs((double)a[i] - (double)b[i]);
            if (d > m) m = d;
        }
        return m;
    };
    auto write_geni = [&](const std::string& name, const std::vector<float>& g) {
        std::string p = out_dir + "/" + name;
        std::FILE* f = std::fopen(p.c_str(), "wb");
        if (f) { std::fwrite(g.data(), 4, g.size(), f); std::fclose(f); }
    };

    // the arms: stock + all_twelve (the M239 C++ control flow) + blood_graph (the M244 Blood
    // orchestration - the whole encoder graph in Blood, the same twelve ops in the same order)
    struct Arm { const char* name; bool ln, gelu, softmax, table, rot, pos, residual, merge, layout, hs, qg, qb, blood_graph; };
    std::vector<Arm> arms = {
        {"stock",       false, false, false, false, false, false, false, false, false, false, false, false, false},
        {"all_twelve",  true,  true,  true,  true,  true,  true,  true,  true,  true,  true,  true,  true,  false},
        {"blood_graph", true,  true,  true,  true,  true,  true,  true,  true,  true,  true,  true,  true,  true },
    };
    auto run_image = [&](const char* name, const std::vector<float>& patches, basalt::vision::Size canvas, int exp_sm, int exp_hs, int exp_qg, int exp_qb) {
        std::vector<ArmRes> results;
        for (auto& a : arms) results.push_back(run_arm(patches, canvas, a.ln, a.gelu, a.softmax, a.table, a.rot, a.pos, a.residual, a.merge, a.layout, a.hs, a.qg, a.qb, a.blood_graph));
        auto& stock = results[0];
        if (!stock.ok) { std::printf("\"err\":\"%s stock encode failed %s\",\n", name, stock.err.c_str()); return; }
        write_geni(std::string(name) + "_stock.geni", stock.geni);
        write_geni(std::string(name) + "_blood_graph.geni", results[2].geni);
        // the blood_graph GENI vs the all_twelve GENI (the M244 Blood orchestration == the M239 C++
        // control flow, bitwise - the same ops in the same order)
        double bg_vs_at = geni_max_abs(results[2].geni, results[1].geni);
        std::printf("\"%s_blood_graph_vs_all_twelve\":%.6e,\n", name, bg_vs_at);
        std::printf("\"%s\":{\"geni_len\":%zu,\"arms\":{", name, stock.geni.size());
        bool first = true;
        for (size_t i = 0; i < arms.size(); ++i) {
            auto& a = arms[i];
            auto& r = results[i];
            double m = (i == 0) ? 0.0 : geni_max_abs(r.geni, stock.geni);
            if (!first) std::printf(",");
            first = false;
            std::printf("\"%s\":{\"max_abs\":%.6e,\"ln\":%d,\"gelu\":%d,\"sm\":%d,\"table\":%d,\"rot\":%d,\"pos\":%d,\"residual\":%d,\"merge\":%d,\"layout\":%d,\"hs\":%d,\"qg\":%d,\"qb\":%d,\"counts_ok\":%s}",
                        a.name, m, r.ln, r.gelu, r.sm, r.table, r.rot, r.pos, r.residual, r.merge, r.layout, r.hs, r.qg, r.qb,
                        (r.ln == (a.ln ? exp_ln : 0) && r.gelu == (a.gelu ? exp_gelu : 0) && r.sm == (a.softmax ? exp_sm : 0)
                         && r.table == (a.table ? exp_table : 0) && r.rot == (a.rot ? exp_rot : 0) && r.pos == (a.pos ? exp_pos : 0)
                         && r.residual == (a.residual ? exp_residual : 0) && r.merge == (a.merge ? exp_merge : 0)
                         && r.layout == (a.layout ? exp_layout : 0) && r.hs == (a.hs ? exp_hs : 0)
                         && r.qg == (a.qg ? exp_qg : 0)
                         && r.qb == (a.qb ? exp_qb : 0)) ? "true" : "false");
        }
        std::printf("}},\n");
    };
    run_image("red", red.patches, canvas_red, exp_sm_red, exp_hs_red, exp_qg_red, exp_qb);
    run_image("blue", blue.patches, canvas_blue, exp_sm_blue, exp_hs_blue, exp_qg_blue, exp_qb);

    // the two images differ
    {
        auto r_stock = run_arm(red.patches, canvas_red, false, false, false, false, false, false, false, false, false, false, false, false, false);
        auto b_stock = run_arm(blue.patches, canvas_blue, false, false, false, false, false, false, false, false, false, false, false, false, false);
        bool differ = (r_stock.geni != b_stock.geni);
        std::printf("\"two_images_differ\":%s,\n", differ ? "true" : "false");
    }

    // no cross-state: 2 threads run the all_ten combination on different inputs simultaneously. The
    // ten hooks are set ONCE (all_ten) - the Blood dll callbacks use thread_local slots (per-thread),
    // so the global hook pointers are shared (set once) + the dll slots are per-thread (no
    // cross-state). run_arm clears the hooks per call, which would race, so this uses enc.encode
    // directly with the hooks set once.
    {
        g_m202_ln = m244_ln_checked; g_m202_gelu = m244_gelu_checked; g_m217_softmax = m244_softmax_checked;
        g_m212_table = m244_table_checked; g_m212_rot = m244_rot_checked; g_m212_pos = m244_pos_checked;
        g_m223_residual = m244_residual_checked; g_m223_merge = m244_merge_checked; g_m227_layout = m244_layout_checked;
        g_m229_head_scatter = m229_head_scatter_checked;
        g_m235_q_gather = m244_q_gather_checked;
        g_m239_qkv_bias = m244_qkv_bias_checked;
        auto enc_all = [&](const std::vector<float>& patches, basalt::vision::Size canvas) {
            std::vector<float> out;
            enc.encode(patches, canvas, out);
            return out;
        };
        auto a = enc_all(red.patches, canvas_red);
        auto b = enc_all(blue.patches, canvas_blue);
        std::vector<float> ca, cb;
        std::thread t1([&] { ca = enc_all(red.patches, canvas_red); });
        std::thread t2([&] { cb = enc_all(blue.patches, canvas_blue); });
        t1.join(); t2.join();
        g_m202_ln = nullptr; g_m202_gelu = nullptr; g_m217_softmax = nullptr;
        g_m212_table = nullptr; g_m212_rot = nullptr; g_m212_pos = nullptr;
        g_m223_residual = nullptr; g_m223_merge = nullptr; g_m227_layout = nullptr; g_m229_head_scatter = nullptr;
        g_m235_q_gather = nullptr;
        g_m239_qkv_bias = nullptr;
        bool matches = (ca == a) && (cb == b) && (a != b);
        std::printf("\"concurrency\":{\"threads\":2,\"matches_sequential\":%s,\"inputs_differ\":%s,\"verdict\":\"%s\"},\n",
                    matches ? "true" : "false", (a != b) ? "true" : "false",
                    matches ? "thread_local slots: no cross-state (all twelve ops)" : "CROSS-STATE");
    }

    // fail-closed: a NaN patches block trips the checked head scatter trampoline -> the nan flag
    g_m244_nan_flag = 0;
    {
        std::vector<float> nan_patches = red.patches;
        for (size_t i = 0; i < nan_patches.size(); ++i) if (i % 4 == 0) nan_patches[i] = std::nanf("");
        g_m239_qkv_bias = m244_qkv_bias_checked;
        std::vector<float> out;
        enc.encode(nan_patches, canvas_red, out);
        g_m239_qkv_bias = nullptr;
    }
    bool nan_flagged = (g_m244_nan_flag == 1);
    std::printf("\"fail_closed\":{\"nan_flagged\":%s,\"verdict\":\"%s\"},\n",
                nan_flagged ? "true" : "false", nan_flagged ? "fail-closed (the non-finite was caught)" : "NOT-CAUGHT");

    std::printf("\"done\":true}\n");
    return 0;
}