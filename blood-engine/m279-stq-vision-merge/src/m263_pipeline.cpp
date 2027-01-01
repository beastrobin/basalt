// m263_pipeline.cpp - M263: the vision pipeline DLL wiring the SIX migrated Blood ops (the M202
// layer_norm + gelu, the M217 attention softmax, the M212 RoPE table + rotation + position
// interpolation) into the ACTUAL HTTP vision pipeline, riding the M202/M176 real per-slot GENI spans.
// The same exports as m171_pipeline.cpp (m161_vision_open/info/close, m161_vision_encode,
// m171_vision_encode_patches) plus m263_vision_stats. The encoder is the HOOKED m263_encoder_cpu.cpp
// (the six hooks); the stock GEMM/attention q*k^T + *v/residual stay.
//
// SIX independent opt-ins (default stock): BLOOD_M263_LAYERNORM=1 (m202_ln.dll), BLOOD_M263_GELU=1
// (m202_gelu.dll), BLOOD_M263_SOFTMAX=1 (m217_sm.dll), BLOOD_M263_ROPE_TABLE=1 (m212_table.dll),
// BLOOD_M263_ROPE_ROTATION=1 (m212_rotation.dll), BLOOD_M263_POS_INTERP=1 (m212_pos.dll). Any subset
// or all six. If an opt-in is set but its dll / symbol is missing, open REFUSES (no silent stock
// fallback). Fail-closed: a named callback error (g_m212_err -> rc 8) or a non-finite GENI (rc 7) is
// returned BEFORE the record reaches the inference bridge. BLOOD_M263_INJECT_NAN=1 exercises it.
#include "basalt/core/model_file.hpp"
#include "basalt/vision/mmproj.hpp"
#include "basalt/vision/encoder_cpu.hpp"
#include "gemm_cpu.hpp"
#include <windows.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <string>
#include <vector>
#include <memory>
#include <map>
#include <mutex>

// M263: the m263_host dll (m263_host.dll, bbm263h) - the GENI 20-byte header + embedding bytes
// marshalling + the encoder context shape / layer parameter organization, in Blood.
extern "C" {
void m263_set_geni(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
int64_t m263_geni_marshal();
void m263_set_ctx(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
int64_t m263_ctx_dims();
}

// the hooked encoder's callback hooks (m263_encoder_cpu.cpp, namespace basalt::vision)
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
extern int g_m212_err;
extern int g_m244_blood_graph;
extern int g_m244_graph_entry_calls;
}}  // namespace basalt::vision

// the M244 graph dll (m244_graph.dll) thin ABI - the whole-encoder graph orchestration in Blood
extern "C" {
void m244_set_ophooks(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
void m244_set_gemm(uint64_t, uint64_t);
uint64_t m244_read_counts(int);
}

extern "C" {
int64_t m150_open(int64_t, int64_t);
int m150_submit_image(int64_t, const uint8_t*, int64_t, uint64_t*, uint64_t);
int m150_image_meta(int64_t, int64_t, uint64_t*, uint64_t);
int m150_geometry(int64_t, int64_t, uint64_t*, uint64_t);
int m150_preprocess(int64_t, int64_t, float*, uint64_t, int64_t, uint64_t*, uint64_t);
}

// M294: the BLOOD-IFIED M150 VISION-BRIDGE ROUTING (m294_m150.dll, bbm294m). The vision input
// routing host (the slot management + the alignment record + the format sniff + the geometry + the
// preprocess chain orchestration) in Blood; the C++ keeps the underlying image library (the stb
// decode + the stock preprocessing). The m161_vision_encode stock route calls this Blood routing
// (m294_open + the m294_m150_run_c command dispatch) instead of the C++ m150 bridge.
//   cmd 0 = submit_image(h, data_ptr, n, slot_ptr_out); cmd 1 = image_meta(h, slot, meta5_out);
//   cmd 2 = geometry(h, slot, geo4_out); cmd 3 = preprocess(h, slot, patches_out, cap) -> the copied
//   float count (the "got"); cmd 4 = submit_tokens(h, n); cmd 5 = align(h, seq_out, cap) -> the count.
extern "C" {
int64_t m294_open(int64_t, int64_t);
int m294_close(int64_t);
int64_t m294_image_count(int64_t);
int64_t m294_max_images(int64_t);
int64_t m294_max_image_bytes(int64_t);
int64_t m294_m150_run_c(int64_t cmd, int64_t h, int64_t slot, int64_t a, int64_t b, int64_t c);
}

typedef int (*m202_ln_fn)(const float*, const float*, const float*, float*, int, int, float);
typedef int (*m202_gelu_fn)(const float*, const float*, float*, int, int);
typedef int (*m217_softmax_fn)(float*, int, int, float);
typedef int (*m212_table_fn)(int, int, float, float*, float*);
typedef int (*m212_rot_fn)(const float*, const float*, const float*, float*, int, int, int, int);
typedef int (*m212_pos_fn)(const float*, const float*, const float*, int, int, int, int, int);
typedef int (*m263_residual_fn)(float*, const float*, const float*, int, int);
typedef int (*m263_merge_fn)(float*, const float*, int, int);
typedef int (*m263_layout_fn)(const float*, float*, float*, int, int, int, int);
typedef int (*m263_head_scatter_fn)(const float*, float*, int, int, int, int, int);
typedef int (*m263_q_gather_fn)(const float*, float*, int, int, int, int, int);
typedef int (*m263_qkv_bias_fn)(float*, const float*, int, int);
namespace {
struct Vision {
    basalt::core::ModelFile mf;
    basalt::vision::Mmproj mp;
    basalt::vision::CpuEncoder enc;
    int64_t bridge = 0;
    int threads = 2;
    // Every open refusal/exception owns exactly this routing handle. After
    // the destructor body, member destruction is enc then mp then mf, so
    // the encoder never outlives its mapped weights.
    ~Vision() { if (bridge > 0) m294_close(bridge); }
};
std::map<int64_t,std::unique_ptr<Vision>> g_visions;
int64_t g_next_vision = 1;
// The encoder hooks and GENI marshaller are process-global. Hold the owner
// across encode/close/open/telemetry, not just lookup; no dangling raw borrow.
std::mutex g_vision_mtx;
Vision* get(int64_t h) {
    const auto it=g_visions.find(h);
    return it==g_visions.end()?nullptr:it->second.get();
}

// This process owns a single hook configuration, frozen at its first
// successful open. A refused first open has no published hooks and can
// retry. Once frozen, change the opt-ins by restarting the process; never
// silently change hooks used by an existing or later encoder.
constexpr uint32_t graph_bit=1u<<12;
constexpr uint32_t op_mask=graph_bit-1;
bool hooks_ready=false;
uint32_t hooks_mask=0;
const char* const hook_env[13]={
    "BLOOD_M263_LAYERNORM",
    "BLOOD_M263_GELU",
    "BLOOD_M263_SOFTMAX",
    "BLOOD_M263_ROPE_TABLE",
    "BLOOD_M263_ROPE_ROTATION",
    "BLOOD_M263_POS_INTERP",
    "BLOOD_M263_RESIDUAL",
    "BLOOD_M263_MERGE",
    "BLOOD_M263_LAYOUT",
    "BLOOD_M263_HEAD_SCATTER",
    "BLOOD_M263_Q_GATHER",
    "BLOOD_M263_QKV_BIAS",
    "BLOOD_M244_GRAPH"
};
uint32_t requested_hooks() {
    uint32_t mask=0;
    for(unsigned i=0;i<13;++i) {
        const char* value=std::getenv(hook_env[i]);
        if(value && value[0]=='1')mask|=1u<<i;
    }
    return mask;
}
struct PendingHooks {
    HMODULE mods[12]{};
    m202_ln_fn ln=nullptr;
    m202_gelu_fn gelu=nullptr;
    m217_softmax_fn softmax=nullptr;
    m212_table_fn table=nullptr;
    m212_rot_fn rot=nullptr;
    m212_pos_fn pos=nullptr;
    m263_residual_fn residual=nullptr;
    m263_merge_fn merge=nullptr;
    m263_layout_fn layout=nullptr;
    m263_head_scatter_fn head_scatter=nullptr;
    m263_q_gather_fn q_gather=nullptr;
    m263_qkv_bias_fn qkv_bias=nullptr;
    PendingHooks()=default;
    PendingHooks(const PendingHooks&)=delete;
    PendingHooks& operator=(const PendingHooks&)=delete;
    ~PendingHooks(){for(auto mod:mods)if(mod)FreeLibrary(mod);}
    template<typename T>
    bool load(unsigned i,const wchar_t* dll,const char* symbol,T& fn) {
        wchar_t path[MAX_PATH];
        DWORD n=GetModuleFileNameW(NULL,path,MAX_PATH);
        if(!n || n>=MAX_PATH)return false;
        wchar_t* slash=wcsrchr(path,L'\\');
        if(!slash)return false;
        const size_t prefix=(size_t)(slash+1-path), chars=wcslen(dll)+1;
        if(chars>MAX_PATH-prefix)return false;
        std::memcpy(slash+1,dll,chars*sizeof(wchar_t));
        mods[i]=LoadLibraryExW(path,NULL,LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);
        if(!mods[i])return false;
        fn=(T)GetProcAddress(mods[i],symbol);
        return fn!=nullptr;
    }
    bool prepare(uint32_t mask) {
        if((mask & (1u<<0)) && !load(0,L"m202_ln.dll","m202_ln",ln))return false;
        if((mask & (1u<<1)) && !load(1,L"m202_gelu.dll","m202_gelu",gelu))return false;
        if((mask & (1u<<2)) && !load(2,L"m217_sm.dll","m217_softmax",softmax))return false;
        if((mask & (1u<<3)) && !load(3,L"m212_table.dll","m212_table",table))return false;
        if((mask & (1u<<4)) && !load(4,L"m212_rotation.dll","m212_rot",rot))return false;
        if((mask & (1u<<5)) && !load(5,L"m212_pos.dll","m212_pos",pos))return false;
        if((mask & (1u<<6)) && !load(6,L"m223_residual.dll","m223_residual",residual))return false;
        if((mask & (1u<<7)) && !load(7,L"m223_merge.dll","m223_merge",merge))return false;
        if((mask & (1u<<8)) && !load(8,L"m227_layout.dll","m227_layout",layout))return false;
        if((mask & (1u<<9)) && !load(9,L"m229_hs.dll","m229_head_scatter",head_scatter))return false;
        if((mask & (1u<<10)) && !load(10,L"m235_qg.dll","m235_q_gather",q_gather))return false;
        if((mask & (1u<<11)) && !load(11,L"m239_qb.dll","m239_qkv_bias",qkv_bias))return false;
        return !(mask&graph_bit) || (mask&op_mask)==op_mask;
    }
    // Only after owner insertion succeeds. Graph setters have the existing
    // void C ABI, and all their inputs have been validated above. The module
    // references are deliberately pinned for the rest of this process.
    void publish(uint32_t mask) noexcept {
        if(mask&graph_bit) {
            m244_set_ophooks((uint64_t)(void*)ln,(uint64_t)(void*)gelu,(uint64_t)(void*)softmax,
                (uint64_t)(void*)table,(uint64_t)(void*)rot,(uint64_t)(void*)pos,
                (uint64_t)(void*)residual,(uint64_t)(void*)merge,(uint64_t)(void*)layout,
                (uint64_t)(void*)head_scatter,(uint64_t)(void*)q_gather,(uint64_t)(void*)qkv_bias);
            m244_set_gemm((uint64_t)(void*)&basalt::vision::gemm_bf16w,(uint64_t)(void*)&basalt::vision::gemm_f32w);
        }
        basalt::vision::g_m202_ln=ln;
        basalt::vision::g_m202_gelu=gelu;
        basalt::vision::g_m217_softmax=softmax;
        basalt::vision::g_m212_table=table;
        basalt::vision::g_m212_rot=rot;
        basalt::vision::g_m212_pos=pos;
        basalt::vision::g_m223_residual=residual;
        basalt::vision::g_m223_merge=merge;
        basalt::vision::g_m227_layout=layout;
        basalt::vision::g_m229_head_scatter=head_scatter;
        basalt::vision::g_m235_q_gather=q_gather;
        basalt::vision::g_m239_qkv_bias=qkv_bias;
        basalt::vision::g_m244_blood_graph=(mask&graph_bit)?1:0;
        for(auto& mod:mods)mod=nullptr;
        hooks_mask=mask;
        hooks_ready=true;
    }
};

void m263_inject_nan(std::vector<float>& patches) {
    const char* inj = std::getenv("BLOOD_M263_INJECT_NAN");
    if (!inj || inj[0] != '1') return;
    size_t k = patches.size() / 4;
    for (size_t i = 0; i < k; i++) patches[i * 4] = std::nanf("");
}

bool m263_geni_finite(const std::vector<float>& emb) {
    for (float v : emb) if (!std::isfinite(v)) return false;
    return true;
}
}

extern "C" __declspec(dllexport) int64_t m161_vision_open(const char* pack, int threads) {
    if (!pack || !*pack) return 0;
    if (threads < 1) threads = 1;
    if (threads > 2) threads = 2;
    std::lock_guard<std::mutex> lk(g_vision_mtx);
    if(g_next_vision==INT64_MAX)return 0;
    try {
    auto v=std::make_unique<Vision>();
    std::string err;
    if (!v->mf.open(pack, err)) { return 0; }
    auto range = v->mf.range("vision/mmproj");
    // M309: Muse Glimmer has no "vision/mmproj" section - its vision tower lives in the pack's
    // meta.tensors (absolute file offsets) with the geometry in meta.gguf_kv. A synthetic GGUF
    // mmproj (the Qwen3-VL CLIP layout the CpuEncoder runs, the Muse Glimmer vision tensors
    // dequantised onto it) is generated beside the pack as "<pack>.muse-mmproj.gguf" by
    // muse_mmproj_synth.py; open it when the pack states a Muse Glimmer vision tower.
    bool muse_synth = false;
    if (range.bytes == 0) {
        std::string merr;
        if (!v->mf.load_meta(merr)) { fprintf(stderr, "[m309] muse load_meta FAIL: %s\n", merr.c_str()); return 0; }
        const auto* kv = v->mf.meta().get("gguf_kv");
        fprintf(stderr, "[m309] muse load_meta ok, gguf_kv=%p\n", (const void*) kv);
        if (kv && kv->get("museglimmer.vision.block_count")) {
            std::string synth = std::string(pack) + ".muse-mmproj.gguf";
            basalt::core::FileRange sr{synth, 0, 0};
            fprintf(stderr, "[m309] muse synth path=%s exists=%d\n", synth.c_str(), (int) sr.exists());
            if (sr.exists()) { range = sr; muse_synth = true; }
        }
    }
    if (range.bytes == 0 && !muse_synth) { fprintf(stderr, "[m309] muse no synth, refuse\n"); return 0; }
    if (!v->mp.open(range, err)) { fprintf(stderr, "[m309] muse mp.open FAIL: %s\n", err.c_str()); return 0; }
    if (!v->enc.init(v->mp, threads, true, false, err)) { fprintf(stderr, "[m309] muse enc.init FAIL: %s\n", err.c_str()); return 0; }
    // M328: open the routing handle at the m294 max (256 slots, the M303 video-frame cap); the app sets the per-request slot
    // budget (the request's image/frame count) via m161_vision_set_budget, so a video request
    // sampling up to the M303 256-frame cap no longer dies at the old hardcoded 8-slot default.
    v->bridge = m294_open(256, 8388608);
    if (v->bridge == 0) { return 0; }
    v->threads = threads;
    // No partially loaded callback is visible on a missing DLL, missing
    // symbol, graph prerequisite, exception or owner-allocation failure.
    const uint32_t requested=requested_hooks();
    if(hooks_ready && requested!=hooks_mask)return 0;
    PendingHooks pending;
    if(!hooks_ready && !pending.prepare(requested))return 0;
    const auto h=g_next_vision;
    g_visions.emplace(h,std::move(v));
    if(!hooks_ready)pending.publish(requested);
    ++g_next_vision;
    return h;
    } catch (...) { return 0; }
}

// One image's bytes -> one GENI record into out. 0 ok; 1 bad handle/args; 2 decode failed; 3
// meta/geometry; 4 preprocess; 5 encode; 6 the output buffer is too small; 7 a non-finite GENI;
// 8 the Blood callback named an error (the m2xx abi codes).
extern "C" __declspec(dllexport) int m161_vision_encode(int64_t h, const uint8_t* img, int64_t len,
                                                        uint8_t* out, int64_t cap, int64_t* out_len) {
    std::lock_guard<std::mutex> lk(g_vision_mtx);
    Vision* v = get(h);
    if (!v || !img || len <= 0 || !out || cap < 0 || !out_len) return 1;
    *out_len = 0;
    try {
    uint64_t slot_u = 0;
    // M294: the Blood vision input routing (m294_m150.dll). cmd 0 = submit_image (the header guard +
    // the stb decode + the format sniff + the slot push + the seq push); the slot index lands in slot_u.
    if (m294_m150_run_c(0, v->bridge, 0, (int64_t)(uintptr_t)img, len, (int64_t)(uintptr_t)&slot_u) != 0) return 2;
    int64_t slot = (int64_t)slot_u;
    uint64_t meta5[5] = {0, 0, 0, 0, 0};
    uint64_t geo4[4] = {0, 0, 0, 0};
    // cmd 1 = image_meta (fmt/w/h/comp_size/rgb_size), cmd 2 = geometry (the fit_size canvas +
    // merged_tokens + patch count)
    if (m294_m150_run_c(1, v->bridge, slot, (int64_t)(uintptr_t)meta5, 0, 0) != 0
        || m294_m150_run_c(2, v->bridge, slot, (int64_t)(uintptr_t)geo4, 0, 0) != 0) return 3;
    int64_t cw = (int64_t)geo4[0], ch = (int64_t)geo4[1], np = (int64_t)geo4[3];
    std::vector<float> patches((size_t)np * 768u);
    // cmd 3 = preprocess (the fit_size -> to_canvas -> normalize_planar -> patchify chain); returns
    // the copied float count (the "got"), which must equal patches.size().
    int64_t got = m294_m150_run_c(3, v->bridge, slot, (int64_t)(uintptr_t)patches.data(), (int64_t)patches.size(), 0);
    if (got < 0 || got != (int64_t)patches.size()) return 4;
    m263_inject_nan(patches);
    const auto& hp = v->mp.hp();
    basalt::vision::Size canvas{(int)cw, (int)ch};
    std::vector<float> emb;
    basalt::vision::g_m212_err = 0;
    if (!v->enc.encode(patches, canvas, emb)) return 5;
    if (basalt::vision::g_m212_err != 0) return 8;
    if (!m263_geni_finite(emb)) return 7;
    int64_t rows = (int64_t)emb.size() / hp.proj;
    // M263: the GENI 20-byte header + embedding bytes marshalling in Blood (the header field selection /
    // order + the need computation + the marshalling orchestration; the raw memory writes stay in C).
    m263_set_geni((uint64_t)emb.data(), (uint64_t)emb.size(), (uint64_t)rows, (uint64_t)(cw / 32),
                  (uint64_t)(ch / 32), (uint64_t)hp.proj, (uint64_t)out, (uint64_t)cap);
    int64_t need = m263_geni_marshal();
    if (need < 0) return 6;  // cap < need
    *out_len = need;
    return 0;
    } catch (...) { *out_len=0; return 5; }
}

extern "C" __declspec(dllexport) int m171_vision_encode_patches(int64_t h, const float* patches,
        int64_t n_floats, int64_t cw, int64_t ch, uint8_t* out, int64_t cap, int64_t* out_len) {
    if(!out_len)return 1;
    *out_len=0;
    std::lock_guard<std::mutex> lk(g_vision_mtx);
    Vision* v=get(h);
    if(!v||!patches||n_floats<=0||cw<=0||ch<=0||cw>131072||ch>131072||
       cw%32||ch%32||!out||cap<0)return 1;
    // Fixed M169 patch/merge geometry, bounded before vector construction or signed narrowing.
    const int64_t rows=(cw/32)*(ch/32);
    if(rows<1||rows>4096||n_floats!=rows*4*768)return 2;
    const auto& hp=v->mp.hp();
    const int64_t proj=hp.proj;
    if(proj<=0||proj>INT32_MAX)return 2;
    const uint64_t elems=uint64_t(rows)*uint64_t(proj);
    const uint64_t need_expected=20+elems*4;
    if(need_expected>20u+16384ull*2048ull*4ull||need_expected>uint64_t(cap))return 6;
    try {
        basalt::vision::Size canvas{int(cw),int(ch)};
        std::vector<float> pv(patches,patches+n_floats);
        if(!m263_geni_finite(pv))return 7;
        m263_inject_nan(pv);
        std::vector<float> emb;
        basalt::vision::g_m212_err=0;
        if(!v->enc.encode(pv,canvas,emb))return 5;
        if(basalt::vision::g_m212_err!=0)return 8;
        if(emb.size()!=elems||!m263_geni_finite(emb))return 7;
        m263_set_geni(uint64_t(emb.data()),uint64_t(emb.size()),uint64_t(rows),uint64_t(cw/32),
                      uint64_t(ch/32),uint64_t(proj),uint64_t(out),uint64_t(cap));
        const int64_t need=m263_geni_marshal();
        if(need<0||uint64_t(need)!=need_expected)return 6;
        *out_len=need;return 0;
    } catch(...){return 5;}
}

extern "C" __declspec(dllexport) int m161_vision_info(int64_t h, int* rows_cap, int* embd_out) {
    (void)rows_cap;
    std::lock_guard<std::mutex> lk(g_vision_mtx);
    Vision* v = get(h);
    if (!v) return 1;
    if (embd_out) *embd_out = (int)v->mp.hp().proj;
    return 0;
}

extern "C" __declspec(dllexport) void m161_vision_close(int64_t h) {
    std::lock_guard<std::mutex> lk(g_vision_mtx);
    g_visions.erase(h);  // destructor also handles open failures; stale IDs are never reused
}

// M328: the per-request slot budget (the request's image/frame count). The app sets it after open
// so a video request sampling up to the M303 256-frame cap does not die at the old 8-slot default.
// 0 ok; 1 bad handle; else the m294 set_budget rc.
extern "C" __declspec(dllexport) int m161_vision_set_budget(int64_t h, int64_t max_images, int64_t max_image_bytes) {
    std::lock_guard<std::mutex> lk(g_vision_mtx);
    Vision* v = get(h);
    if (!v) return 1;
    return (int)m294_m150_run_c(7, v->bridge, 0, max_images, max_image_bytes, 0);
}

// M328: the alignment record readback (the seq: one -(slot+1) per submitted image, in submit
// order). Returns the count written; the app verifies it matches its row count + order.
// -1 bad handle/args; else the m294 seq_get count.
extern "C" __declspec(dllexport) int64_t m161_vision_align(int64_t h, int64_t* seq_out, int64_t cap) {
    std::lock_guard<std::mutex> lk(g_vision_mtx);
    Vision* v = get(h);
    if (!v || !seq_out || cap < 0) return -1;
    return m294_m150_run_c(5, v->bridge, 0, (int64_t)(uintptr_t)seq_out, cap, 0);
}

// M328: the handle's live image-slot count (what the budget bounds). -1 bad handle.
extern "C" __declspec(dllexport) int64_t m161_vision_image_count(int64_t h) {
    std::lock_guard<std::mutex> lk(g_vision_mtx);
    Vision* v = get(h);
    if (!v) return -1;
    return m294_image_count(v->bridge);
}

// M328: live entries only; a closed ID is never reused, and its entry is erased.
extern "C" __declspec(dllexport) int64_t m263_handle_count() {
    std::lock_guard<std::mutex> lk(g_vision_mtx);
    return (int64_t)g_visions.size();
}

// M263: the callback stats - the six cumulative Blood callback counts (the LN 2*layers+1 per encode,
// the gelu layers+1, the softmax 27*heads*nqb, the table 1, the rot layers, the pos 1) + the last
// named callback error (0 ok). The app reads these to prove which Blood ops ran (the counts) + to
// fail-closed on a callback error.
extern "C" __declspec(dllexport) int m263_vision_stats(int64_t h, int* ln_calls, int* gelu_calls, int* sm_calls,
                                                        int* table_calls, int* rot_calls, int* pos_calls,
                                                        int* residual_calls, int* merge_calls, int* layout_calls, int* head_scatter_calls, int* q_gather_calls, int* qkv_bias_calls, int* graph_entry_calls, int* err_out) {
    std::lock_guard<std::mutex> lk(g_vision_mtx);
    if(h!=0 && !get(h))return 1;  // h=0 is documented process telemetry
    // M263: the graph entry count (the number of Blood graph encodes) + the twelve per-op counts.
    // The twelve counts come from the graph dll (m244_read_counts, incremented by the ABI wrappers)
    // when the BLOOD_M244_GRAPH graph route is active, else from the encoder (the M239 C++ control
    // flow's hook sites).
    if (graph_entry_calls) *graph_entry_calls = basalt::vision::g_m244_graph_entry_calls;
    if (basalt::vision::g_m244_blood_graph) {
        // the Blood graph arm: the graph dll's counts
        if (ln_calls) *ln_calls = (int)m244_read_counts(0);
        if (gelu_calls) *gelu_calls = (int)m244_read_counts(1);
        if (sm_calls) *sm_calls = (int)m244_read_counts(2);
        if (table_calls) *table_calls = (int)m244_read_counts(3);
        if (rot_calls) *rot_calls = (int)m244_read_counts(4);
        if (pos_calls) *pos_calls = (int)m244_read_counts(5);
        if (residual_calls) *residual_calls = (int)m244_read_counts(6);
        if (merge_calls) *merge_calls = (int)m244_read_counts(7);
        if (layout_calls) *layout_calls = (int)m244_read_counts(8);
        if (head_scatter_calls) *head_scatter_calls = (int)m244_read_counts(9);
        if (q_gather_calls) *q_gather_calls = (int)m244_read_counts(10);
        if (qkv_bias_calls) *qkv_bias_calls = (int)m244_read_counts(11);
    } else {
        // the all12 arm (the M239 C++ control flow): the encoder's counts
        if (ln_calls) *ln_calls = basalt::vision::g_m202_ln_calls;
        if (gelu_calls) *gelu_calls = basalt::vision::g_m202_gelu_calls;
        if (sm_calls) *sm_calls = basalt::vision::g_m217_softmax_calls.load();
        if (table_calls) *table_calls = basalt::vision::g_m212_table_calls;
        if (rot_calls) *rot_calls = basalt::vision::g_m212_rot_calls;
        if (pos_calls) *pos_calls = basalt::vision::g_m212_pos_calls;
        if (residual_calls) *residual_calls = basalt::vision::g_m223_residual_calls;
        if (merge_calls) *merge_calls = basalt::vision::g_m223_merge_calls;
        if (layout_calls) *layout_calls = basalt::vision::g_m227_layout_calls;
        if (head_scatter_calls) *head_scatter_calls = basalt::vision::g_m229_head_scatter_calls.load();
        if (q_gather_calls) *q_gather_calls = basalt::vision::g_m235_q_gather_calls.load();
        if (qkv_bias_calls) *qkv_bias_calls = basalt::vision::g_m239_qkv_bias_calls.load();
    }
    if (err_out) *err_out = basalt::vision::g_m212_err;
    return 0;
}
// Legacy M195 frontend shim still resolves this export from m161_pipeline.dll.
// Use the exact M263 telemetry source (including the Blood graph arm), never a
// separate counter or a fabricated success. Errors remain the latest actual
// encoder callback error, as in the complete M263 statistics.
extern "C" __declspec(dllexport) int m195_vision_stats(int64_t h, int* calls_out, int* err_out) {
    return m263_vision_stats(h, calls_out,
                            nullptr, nullptr,           // GELU, softmax
                            nullptr, nullptr, nullptr,  // table, rotation, position
                            nullptr, nullptr, nullptr,  // residual, merge, layout
                            nullptr, nullptr, nullptr,  // head scatter, q gather, QKV bias
                            nullptr,                    // graph entry
                            err_out);
}
