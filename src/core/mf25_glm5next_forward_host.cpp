// src/core/mf25_glm5next_forward_host.cpp - the MF25 GLM5Next forward.cpp actual host layer visit / cache / adapter /
// draft / state shape Blood ABI bridge. Loads blood_m193.dll once, packs each decision's flat input the pure Blood
// mf25_glm5next_forward_host export expects and hands the decision back. The stock glm5next forward.cpp GlmForward::
// GlmForward geometry validate, draft_selection_stride, kda_first_floats, run's validate / layer visit,
// checkpoint_bytes consume it under BLOOD_MF25_GLM5NEXT_FORWARD_HOST=1; a missing DLL or a Blood error falls back to
// stock (safe).
#include "basalt/core/mf25_glm5next_forward_host.hpp"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace {
void wr_u64(uint8_t* b, size_t off, uint64_t v) { memcpy(b + off, &v, 8); }
uint64_t rd_u64(const uint8_t* b, size_t off) { uint64_t v = 0; memcpy(&v, b + off, 8); return v; }

std::atomic<uint64_t> g_mf25_calls{0};
thread_local basalt::core::mf25::Mf25Status g_mf25_status = basalt::core::mf25::Mf25Status::Ok;

#ifdef _WIN32
typedef uint64_t (*Mf25Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
Mf25Fn g_mf25 = nullptr;
bool g_mf25_tried = false;
bool mf25_load(std::string& err) {
    if (g_mf25 != nullptr) return true;
    if (g_mf25_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_mf25_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_MF25_GLM5NEXT_FORWARD_HOST=1 but blood_m193.dll did not load"; return false; }
    g_mf25 = (Mf25Fn) GetProcAddress(h, "mf25_glm5next_forward_host");
    if (g_mf25 == nullptr) { err = "blood_m193.dll is missing mf25_glm5next_forward_host"; return false; }
    return true;
}
bool mf25_run(std::vector<uint8_t>& in, std::vector<uint8_t>& out, std::string& err) {
    using basalt::core::mf25::Mf25Status;
    if (!mf25_load(err)) { g_mf25_status = Mf25Status::DllFail; return false; }
    std::vector<uint8_t> errbuf(512, 0);
    uint64_t rc = 1;
    try {
        rc = g_mf25(in.data(), in.size(), out.data(), out.size(), errbuf.data(), errbuf.size());
    } catch (...) {
        g_mf25_status = Mf25Status::Exc; err = "Blood mf25 dispatch threw"; return false;
    }
    if (rc == 0) {
        g_mf25_status = Mf25Status::Ok;
        g_mf25_calls.fetch_add(1, std::memory_order_relaxed);   // count only success (Ok).
        return true;
    }
    err.assign((char*) errbuf.data());
    if (rc == 2) {   // typed unsupported: stock fallback, NOT counted as success.
        if (err.empty()) err = "Blood mf25 typed unsupported";
        g_mf25_status = Mf25Status::Unsupported; return false;
    }
    if (err.empty()) err = "Blood mf25 plan failed";
    g_mf25_status = Mf25Status::BloodErr; return false;
}
#endif
}  // namespace

namespace basalt::core::mf25 {

bool blood_mf25_enabled() {
    const char* e = std::getenv("BLOOD_MF25_GLM5NEXT_FORWARD_HOST");
    return e != nullptr && std::string(e) == "1";
}
Mf25Status last_status() { return g_mf25_status; }
uint64_t call_count() { return g_mf25_calls.load(std::memory_order_relaxed); }

GeometryValidateCheck blood_geometry_validate(int64_t n_embd, int64_t D, int64_t n_vocab, int64_t kpool,
                                              int64_t idx_top_k, int64_t conv, int64_t kda_head_dim, int64_t kv_lora,
                                              int64_t n_head, int64_t idx_dim, int64_t v_dim, int64_t n_expert,
                                              int64_t gate_lower_bound) {
#ifdef _WIN32
    std::vector<uint8_t> in(112, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 0);
    wr_u64(in.data(), 8, (uint64_t) n_embd);
    wr_u64(in.data(), 16, (uint64_t) D);
    wr_u64(in.data(), 24, (uint64_t) n_vocab);
    wr_u64(in.data(), 32, (uint64_t) kpool);
    wr_u64(in.data(), 40, (uint64_t) idx_top_k);
    wr_u64(in.data(), 48, (uint64_t) conv);
    wr_u64(in.data(), 56, (uint64_t) kda_head_dim);
    wr_u64(in.data(), 64, (uint64_t) kv_lora);
    wr_u64(in.data(), 72, (uint64_t) n_head);
    wr_u64(in.data(), 80, (uint64_t) idx_dim);
    wr_u64(in.data(), 88, (uint64_t) v_dim);
    wr_u64(in.data(), 96, (uint64_t) n_expert);
    wr_u64(in.data(), 104, (uint64_t) gate_lower_bound);
    GeometryValidateCheck r{false, 0};
    if (!mf25_run(in, out, err)) return r;
    r.ok = rd_u64(out.data(), 0) != 0;
    r.error_code = (int) rd_u64(out.data(), 8);
    return r;
#else
    (void) n_embd; (void) D; (void) n_vocab; (void) kpool; (void) idx_top_k; (void) conv; (void) kda_head_dim;
    (void) kv_lora; (void) n_head; (void) idx_dim; (void) v_dim; (void) n_expert; (void) gate_lower_bound;
    return {false, 0};
#endif
}

uint64_t blood_draft_selection_stride(uint64_t context, uint64_t kpool, uint64_t idx_top_k) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 1);
    wr_u64(in.data(), 8, context);
    wr_u64(in.data(), 16, kpool);
    wr_u64(in.data(), 24, idx_top_k);
    if (!mf25_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) context; (void) kpool; (void) idx_top_k; return 0;
#endif
}

uint64_t blood_kda_first_floats(uint64_t n_head, uint64_t kda_head_dim, int64_t conv) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 2);
    wr_u64(in.data(), 8, n_head);
    wr_u64(in.data(), 16, kda_head_dim);
    wr_u64(in.data(), 24, (uint64_t) conv);
    if (!mf25_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) n_head; (void) kda_head_dim; (void) conv; return 0;
#endif
}

ForwardRunValidateCheck blood_forward_run_validate(int64_t n_tokens, int64_t pos, int64_t context, int64_t seq) {
#ifdef _WIN32
    std::vector<uint8_t> in(40, 0), out(16, 0);
    std::string err;
    wr_u64(in.data(), 0, 3);
    wr_u64(in.data(), 8, (uint64_t) n_tokens);
    wr_u64(in.data(), 16, (uint64_t) pos);
    wr_u64(in.data(), 24, (uint64_t) context);
    wr_u64(in.data(), 32, (uint64_t) seq);
    ForwardRunValidateCheck r{false, 0};
    if (!mf25_run(in, out, err)) return r;
    r.ok = rd_u64(out.data(), 0) != 0;
    r.error_code = (int) rd_u64(out.data(), 8);
    return r;
#else
    (void) n_tokens; (void) pos; (void) context; (void) seq; return {false, 0};
#endif
}

ForwardLayerVisitCheck blood_forward_layer_visit(uint64_t layer, uint64_t n_model_layers, bool is_mla) {
#ifdef _WIN32
    std::vector<uint8_t> in(32, 0), out(24, 0);
    std::string err;
    wr_u64(in.data(), 0, 4);
    wr_u64(in.data(), 8, layer);
    wr_u64(in.data(), 16, n_model_layers);
    wr_u64(in.data(), 24, is_mla ? 1 : 0);
    ForwardLayerVisitCheck r{0, 0, 0};
    if (!mf25_run(in, out, err)) return r;
    r.is_mla_layer = rd_u64(out.data(), 0);
    r.visit_kind = rd_u64(out.data(), 8);
    r.layer = rd_u64(out.data(), 16);
    return r;
#else
    (void) layer; (void) n_model_layers; (void) is_mla; return {0, 0, 0};
#endif
}

uint64_t blood_checkpoint_bytes(int64_t nextn, uint64_t n_embd, uint64_t context, uint64_t kpool, uint64_t idx_top_k) {
#ifdef _WIN32
    std::vector<uint8_t> in(48, 0), out(8, 0);
    std::string err;
    wr_u64(in.data(), 0, 5);
    wr_u64(in.data(), 8, (uint64_t) nextn);
    wr_u64(in.data(), 16, n_embd);
    wr_u64(in.data(), 24, context);
    wr_u64(in.data(), 32, kpool);
    wr_u64(in.data(), 40, idx_top_k);
    if (!mf25_run(in, out, err)) return 0;
    return rd_u64(out.data(), 0);
#else
    (void) nextn; (void) n_embd; (void) context; (void) kpool; (void) idx_top_k; return 0;
#endif
}

}  // namespace basalt::core::mf25
