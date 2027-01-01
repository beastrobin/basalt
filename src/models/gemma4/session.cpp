// src/models/gemma4/session.cpp - a Gemma 4 session's setup: the forward scratch its sessions share, the session's own
// buffers, and make_session.
#include "models/gemma4/session_internal.hpp"
#include "basalt/core/mf32_gemma4_session_state.hpp"
#include "basalt/core/mf40_shape_max.hpp"  // MF40: shared scratch maxima and typed fallback
#include "basalt/core/alloc_granule.hpp"

namespace basalt::models::gemma4 {

Shared::~Shared() {
    if (owner) owner->set_prompt(nullptr);
    for (void* p : bufs) cudaFree(p);
}

namespace {

// The forward's scratch of `R` rows, one allocation each through `a` (bytes -> pointer, null once one failed): what
// Shared::init allocates and what attach_bytes counts. `blog`: the batch windows' logits.
template <class A>
void lay_shared(Shared& s, const Geometry& g, int64_t F, bool mlp_nvfp4, int64_t R, bool blog, A&& a) {
    const int64_t E = g.n_embd;
    using namespace basalt::core::mf40;
#if defined(BLOOD_MF40_GEMMA4_SESSION_BATCH_ADAPTER_PLANNING) && BLOOD_MF40_GEMMA4_SESSION_BATCH_ADAPTER_PLANNING
    const auto widths = shared_widths(g.n_layers, [&](int l) { return g.shape(l); }, blood_mf40_enabled(),
                                      blood_lay_shared_qkmax, blood_lay_shared_kmax, last_status);
#else
    // Compiled-out builds must not even reference the optional host ABI at link time.
    const auto unused = [](uint64_t, uint64_t, uint64_t) { return 0ull; };
    const auto widths = shared_widths(g.n_layers, [&](int l) { return g.shape(l); }, false,
                                      unused, unused, [] { return Mf40Status::Unsupported; });
#endif
    const int64_t qmax = widths.qmax, kmax = widths.kmax;
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    s.x = f(R * E), s.tmp = f(R * E), s.mlp = f(R * E), s.xr = f(R * E), s.xn = f(R * E);
    s.q = f(R * qmax), s.k = f(R * kmax), s.v = f(R * kmax), s.qp = f(R * qmax);
    s.g_alloc(f, R, F);
    s.act = a(wg::act_bytes(std::max({E, qmax, F})));
    s.attn_scr = f((int64_t) attn_scratch_floats(kRows, g.n_head, std::max(g.hd_swa, g.hd_full)));   // (attn_rows' groups)
    s.blog = blog ? f(R * g.n_vocab) : nullptr;   // a batch window's logits (the side scratch reads prompts: no head)
    s.io = (int32_t*) a(2 * R * 4);
    mlp_workspace(g, F, mlp_nvfp4, s.ws.partial_floats, s.ws.tickets_n);
    if (s.ws.tickets_n) {
        s.ws.partial = f((int64_t) s.ws.partial_floats);
        s.ws.tickets = (int32_t*) a(s.ws.tickets_n * 4);
    }
    if (g.moe()) {
        const int64_t P = R * g.n_used;
        s.rlog = f(R * g.n_expert), s.rw = f(P);
        s.ids = (int32_t*) a((size_t) P * 4);
        s.xq = a((size_t) R * (E / 32) * 36);   // q8_1 blocks of 32 values
        s.ex_ptr = (unsigned long long*) a((size_t) P * 8);
        s.ex_start = (int32_t*) a((size_t) (P + 2) * 4);
        s.ex_ng = (int32_t*) a(4);
        s.ex_dst = (int32_t*) a((size_t) P * 4);
        s.ex_tok = (int32_t*) a((size_t) P * 4);
        s.ex_scr = a(bk::native_expert_scratch_bytes(P, g.n_ff_exp));
        s.ex_rows = f(P * E);
    }
}

// A session's own buffers beside the pool, one allocation each through `a`: the drafter's chain (`d`: its widths, none
// without a drafter), the picks and the logprobs' rows. What Session::init allocates and what attach_bytes counts.
struct DraftWidths {
    int64_t n_embd = 0, n_ff_pad = 0, qmax = 0;
    int n_head = 0;
};
template <class A>
void lay_own(Drafts& ds, int32_t*& pick, float*& lp, const Geometry& g, const DraftWidths* d, A&& a) {
    if (d) {
        const int64_t E = g.n_embd, DE = d->n_embd, F = d->n_ff_pad, qmax = d->qmax;
        auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
        ds.in = f(2 * E), ds.hs = f(DE), ds.q = f(qmax), ds.qp = f(qmax), ds.att = f(qmax), ds.tmp = f(DE), ds.xn = f(DE);
        ds.gt = f(F), ds.up = f(F), ds.h = f(F), ds.mlp = f(DE), ds.logits = f(g.n_vocab);
        // MF40: the lay_own lp/io bytes in pure Blood under BLOOD_MF40_GEMMA4_SESSION_BATCH_ADAPTER_PLANNING (mode 1): ds.lp
        // = kRows * kLogprobStride; ds.io = (2 + kRows + 1) * 4. When blood Ok, the blood lp/io bytes are used (pure Blood
        // output actually consumed); else stock.
        uint64_t lp_b = (uint64_t) kRows * bk::kLogprobStride;
        uint64_t io_b = (2u + kRows + 1u) * 4u;
#if defined(BLOOD_MF40_GEMMA4_SESSION_BATCH_ADAPTER_PLANNING) && BLOOD_MF40_GEMMA4_SESSION_BATCH_ADAPTER_PLANNING
        if (basalt::core::mf40::blood_mf40_enabled()) {
            auto lpv = basalt::core::mf40::blood_lay_own_lp_bytes((uint64_t) kRows, (uint64_t) bk::kLogprobStride);
            if (basalt::core::mf40::last_status() == basalt::core::mf40::Mf40Status::Ok && lpv == lp_b) lp_b = lpv;
            auto iov = basalt::core::mf40::blood_lay_own_io_bytes((uint64_t) kRows, (uint64_t) bk::kLogprobStride);
            if (basalt::core::mf40::last_status() == basalt::core::mf40::Mf40Status::Ok && iov == io_b) io_b = iov;
        }
#endif
        ds.lp = f((int64_t) lp_b), ds.lp_scr = f((int64_t) bk::row_logprobs_scratch_floats(1, g.n_vocab));
        ds.attn_scr = f((int64_t) attn_scratch_floats(1, d->n_head, std::max(g.hd_swa, g.hd_full)));
        ds.act = a(wg::act_bytes(std::max({2 * E, qmax, F})));
        ds.io = (int32_t*) a((size_t) io_b);
    }
    // MF40: the lay_own pick/lp bytes in pure Blood under BLOOD_MF40_GEMMA4_SESSION_BATCH_ADAPTER_PLANNING (mode 2): pick =
    // 4 * 32 = 128; lp = (row_logprobs_scratch_floats(kRows, n_vocab) + kRows * kLogprobStride) * 4. When blood Ok, the blood
    // pick/lp bytes are used (pure Blood output actually consumed); else stock.
    uint64_t pick_b = 4u * 32u;
    uint64_t lp_scratch_b = (bk::row_logprobs_scratch_floats(kRows, g.n_vocab) + (size_t) kRows * bk::kLogprobStride) * 4u;
#if defined(BLOOD_MF40_GEMMA4_SESSION_BATCH_ADAPTER_PLANNING) && BLOOD_MF40_GEMMA4_SESSION_BATCH_ADAPTER_PLANNING
    if (basalt::core::mf40::blood_mf40_enabled()) {
        auto pk = basalt::core::mf40::blood_lay_own_pick_bytes((uint64_t) kRows, (uint64_t) g.n_vocab,
                (uint64_t) bk::row_logprobs_scratch_floats(kRows, g.n_vocab), (uint64_t) bk::kLogprobStride);
        if (basalt::core::mf40::last_status() == basalt::core::mf40::Mf40Status::Ok && pk == pick_b) pick_b = pk;
        auto lsb = basalt::core::mf40::blood_lay_own_lp_scratch_bytes((uint64_t) kRows, (uint64_t) g.n_vocab,
                (uint64_t) bk::row_logprobs_scratch_floats(kRows, g.n_vocab), (uint64_t) bk::kLogprobStride);
        if (basalt::core::mf40::last_status() == basalt::core::mf40::Mf40Status::Ok && lsb == lp_scratch_b) lp_scratch_b = lsb;
    }
#endif
    pick = (int32_t*) a((size_t) pick_b);
    lp = (float*) a((size_t) lp_scratch_b);
}

}  // namespace

uint64_t attach_bytes(const Pack& pack, int64_t n_ff_pad, bool mlp_nvfp4, int64_t context, KvType kv, bool mxfp8, bool drafter, int sessions) {
    const Geometry& g = pack.geo;
    uint64_t sum = 0;
    alignas(16) static uint8_t mark[16];
    const auto count = [&](size_t bytes) -> void* {   // core::device_take's and Shared's least
        sum += core::cuda_malloc_bytes(std::max<size_t>(bytes, 16));
        return mark;
    };
    uint64_t shared_b = 0;
    {
        Shared s;
        uint64_t before = sum;
        lay_shared(s, g, n_ff_pad, mlp_nvfp4, window_rows(sessions, true), sessions > 1, count);
        if (sessions > 1) lay_shared(s, g, n_ff_pad, mlp_nvfp4, kRows, false, count);   // the side scratch
        shared_b = sum - before;
    }
    uint64_t prompt_b = core::cuda_malloc_bytes(PromptPath::bytes(g, n_ff_pad, mlp_nvfp4, context, kv, mxfp8));
    sum += prompt_b;
    DraftWidths d;
    if (drafter) {
        const DrafterGeometry& dg = g.drafter;
        const TensorRef* t = pack.find("assistant.blk.0.ffn_down.weight");
        d.n_embd = dg.n_embd;
        d.n_ff_pad = t && t->shape.size() == 2 ? (int64_t) t->shape[0] : 0;
        d.n_head = dg.n_head;
        int last_swa = -1, last_full = -1;
        for (int l = 0; l < g.n_layers; ++l) (g.swa[(size_t) l] ? last_swa : last_full) = l;
        for (int l = 0; l < dg.n_layers; ++l) {
            const int src = dg.swa[(size_t) l] ? last_swa : last_full;
            if (src >= 0) d.qmax = std::max<int64_t>(d.qmax, (int64_t) dg.n_head * g.shape(src).hd);
        }
    }
    Drafts ds;
    int32_t* pick = nullptr;
    float* lp = nullptr;
    uint64_t before_own = sum;
    for (int i = 0; i < std::max(sessions, 1); ++i) lay_own(ds, pick, lp, g, drafter ? &d : nullptr, count);
    uint64_t drafter_b = sum - before_own;
    // MF32: the attach bytes in pure Blood under BLOOD_MF32_GEMMA4_SESSION_STATE (mode 4): shared + prompt + drafter (the
    // attach bytes). shared_b / prompt_b / drafter_b are the cuda_malloc_bytes-rounded component sums (matching the
    // stock count lambda), so the blood attach == the stock sum.
#ifdef BLOOD_MF32_GEMMA4_SESSION_STATE
    if (basalt::core::mf32::blood_mf32_enabled()) {
        auto attach = basalt::core::mf32::blood_attach_bytes_one(shared_b, prompt_b, drafter_b);
        if (basalt::core::mf32::last_status() == basalt::core::mf32::Mf32Status::Ok)
            return attach;
    }
#endif
    return sum;
}

bool Shared::init(const Gemma4Model& m, int rows, bool main, std::string& err) {
    R = rows;
    bool ok = true;
    auto a = [&](size_t bytes) -> void* {
        void* p = nullptr;
        if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 256)) != cudaSuccess) {
            ok = false;
            return nullptr;
        }
        bufs.push_back(p);
        return p;
    };
    lay_shared(*this, m.geo(), m.n_ff_pad(), m.mlp_nvfp4(), R, main && m.sessions() > 1, a);
    if (ok && ws.tickets_n && cudaMemset(ws.tickets, 0, ws.tickets_n * 4) != cudaSuccess) ok = false;
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the forward's scratch";
        return false;
    }
    if (!main) return true;
    if (!prompt.init(m, err)) return false;
    owner = &m;
    m.set_prompt(&prompt);
    if (m.sessions() > 1) {   // a slot's short prompt chunk beside the batch windows
        side = std::make_unique<Shared>();
        if (!side->init(m, kRows, false, err)) return false;
    }
    return true;
}

Session::~Session() {
    if (stream_) cudaStreamSynchronize(stream_);
    if (moe_stream_) cudaStreamSynchronize(moe_stream_);
    graphs_.clear();
    for (void* p : bufs_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
    for (cudaEvent_t e : stage_ev_)
        if (e) cudaEventDestroy(e);
    if (fork_ev_) cudaEventDestroy(fork_ev_);
    if (join_ev_) cudaEventDestroy(join_ev_);
    if (moe_stream_) cudaStreamDestroy(moe_stream_);
    if (stream_) cudaStreamDestroy(stream_);
}

bool Session::init(std::string& err) {
    int lo = 0, hi = 0;
    cudaDeviceGetStreamPriorityRange(&lo, &hi);
    if (cudaStreamCreateWithPriority(&stream_, cudaStreamNonBlocking, hi) != cudaSuccess) {
        err = "cannot create a stream";
        return false;
    }
    if (g_.moe() &&
        (cudaStreamCreateWithPriority(&moe_stream_, cudaStreamNonBlocking, hi) != cudaSuccess ||
         cudaEventCreateWithFlags(&fork_ev_, cudaEventDisableTiming) != cudaSuccess ||
         cudaEventCreateWithFlags(&join_ev_, cudaEventDisableTiming) != cudaSuccess)) {
        cudaGetLastError();
        err = "cannot create the MoE branch stream";
        return false;
    }
    bool ok = true;
    caches_.assign((size_t) g_.n_layers, SegKv{});
    // with the KV pool the caches come from it as the conversation grows: the full layers' cells side by side in one
    // range of the context, the window layers' rings side by side in one range of the ring (mapped as far as the
    // conversation reaches, like vLLM's sliding-window blocks); the logits are a fixed region, mapped while the session
    // holds a conversation
    size_t logit_bytes = (size_t) kRows * g_.n_vocab * 4, tap_bytes = m_.drafter() ? (size_t) kRows * g_.n_embd * 4 : 0;
    // MF32: the session init logit / tap bytes in pure Blood under BLOOD_MF32_GEMMA4_SESSION_STATE (mode 2): logit_bytes
    // = kRows * n_vocab * 4; tap_bytes = drafter ? kRows * n_embd * 4 : 0 (kRows = 8192).
#ifdef BLOOD_MF32_GEMMA4_SESSION_STATE
    if (basalt::core::mf32::blood_mf32_enabled()) {
        auto lt = basalt::core::mf32::blood_session_init_logit_tap_bytes((uint64_t) kRows, (uint64_t) g_.n_vocab,
                (uint64_t) g_.n_embd, m_.drafter() != nullptr);
        if (basalt::core::mf32::last_status() == basalt::core::mf32::Mf32Status::Ok) {
            logit_bytes = (size_t) lt.logit_bytes;
            tap_bytes = (size_t) lt.tap_bytes;
        }
    }
#endif
    uint8_t* fixed = nullptr;
    std::vector<void*> full_at, ring_at;
    int64_t full_cs = 0, ring_cs = 0, ring_cap = 0;
    size_t full_next = 0, ring_next = 0;
    {
        fixed = (uint8_t*) pooled_.add_fixed(pool_fixed_bytes(g_, m_.drafter() != nullptr), err);
        if (!fixed) return false;
        std::vector<uint64_t> full, ring;
        if (!pool_cells(g_, m_.kv_type(), full, ring, ring_cap)) {
            err = "gemma4: window layers of different windows";
            return false;
        }
        if (!full.empty() && (full_cs = pooled_.add_cells(full, m_.context(), full_at, err)) == 0) return false;
        if (!ring.empty() && (ring_cs = pooled_.add_cells(ring, ring_cap, ring_at, err)) == 0) return false;
        // MF32: the pool cells validate in pure Blood under BLOOD_MF32_GEMMA4_SESSION_STATE (mode 3): full not empty &&
        // full_cs == 0 -> fail (ec 1); ring not empty && ring_cs == 0 -> fail (ec 2); else ok (ec 0).
#ifdef BLOOD_MF32_GEMMA4_SESSION_STATE
        if (basalt::core::mf32::blood_mf32_enabled()) {
            auto v = basalt::core::mf32::blood_pool_cells_validate(!full.empty(), (uint64_t) full_cs, !ring.empty(),
                    (uint64_t) ring_cs);
            if (basalt::core::mf32::last_status() == basalt::core::mf32::Mf32Status::Ok && !v.ok) return false;
        }
#endif
    }
    const auto carve = [&](size_t bytes) {
        void* p = fixed;
        fixed += (bytes + 255) & ~(size_t) 255;
        return p;
    };
    for (int l = 0; l < g_.n_layers; ++l) {
        const LayerShape s = g_.shape(l);
        SegKv& c = caches_[(size_t) l];
        c.cap = s.window > 0 ? (int64_t) s.window + kChunk : m_.context();
        // MF32: the session init segment caches cap in pure Blood under BLOOD_MF32_GEMMA4_SESSION_STATE (mode 1): cap =
        // window > 0 ? window + kChunk : context (the segment caches' cap; kChunk = 4096).
#ifdef BLOOD_MF32_GEMMA4_SESSION_STATE
        if (basalt::core::mf32::blood_mf32_enabled()) {
            auto cap = basalt::core::mf32::blood_session_init_seg_cap((int64_t) s.window, (uint64_t) kChunk,
                    (uint64_t) m_.context());
            if (basalt::core::mf32::last_status() == basalt::core::mf32::Mf32Status::Ok)
                c.cap = (int64_t) cap;
        }
#endif
        if (s.window > 0) {
            c.k = ring_at[ring_next++];
            if (!s.one) c.v = ring_at[ring_next++];
            c.cs = c.vcs = ring_cs;
        } else {
            c.k = full_at[full_next++];
            if (!s.one) c.v = full_at[full_next++];
            c.cs = c.vcs = full_cs;
        }
    }
    logits_ = (float*) carve(logit_bytes);
    {   // what a running slot takes from the pool at least, its window graphs counted in it
        pooled_.set_unmapped(kSessionGraphs);
        m_.set_least(pooled_.least_backing());
    }
    DraftWidths dwid;
    if (const DrafterWeights* dw = m_.drafter()) {
        tap_ = (float*) carve(tap_bytes);
        dwid.n_embd = dw->n_embd;
        dwid.n_ff_pad = dw->n_ff_pad;
        dwid.n_head = dw->layers[0].sh.n_head;
        for (const DrafterLayer& l : dw->layers) dwid.qmax = std::max<int64_t>(dwid.qmax, (int64_t) l.sh.n_head * l.sh.hd);
    }
    lay_own(ds_, pick_, lp_, g_, m_.drafter() ? &dwid : nullptr, [&](size_t bytes) { return alloc(bytes, ok); });
    // MF40: the Session::init pinned staging ds_.io_h/ds_.lp_h in pure Blood under BLOOD_MF40_GEMMA4_SESSION_BATCH_ADAPTER_
    // PLANNING (mode 3): ds_.io_h = (2 + kRows + 1) * 4; ds_.lp_h = kRows * kLogprobStride * 4. When blood Ok, the blood
    // bytes are used (pure Blood output actually consumed); else stock.
    size_t ds_io_h_b = (2 + kRows + 1) * 4, ds_lp_h_b = (size_t) kRows * bk::kLogprobStride * 4;
#if defined(BLOOD_MF40_GEMMA4_SESSION_BATCH_ADAPTER_PLANNING) && BLOOD_MF40_GEMMA4_SESSION_BATCH_ADAPTER_PLANNING
    if (basalt::core::mf40::blood_mf40_enabled()) {
        auto dsh = basalt::core::mf40::blood_session_init_ds_io_h((uint64_t) kStage, (uint64_t) kBatchRows, (uint64_t) kRows, (uint64_t) bk::kLogprobStride);
        if (basalt::core::mf40::last_status() == basalt::core::mf40::Mf40Status::Ok && dsh == ds_io_h_b) ds_io_h_b = (size_t) dsh;
        auto dsl = basalt::core::mf40::blood_session_init_ds_lp_h((uint64_t) kStage, (uint64_t) kBatchRows, (uint64_t) kRows, (uint64_t) bk::kLogprobStride);
        if (basalt::core::mf40::last_status() == basalt::core::mf40::Mf40Status::Ok && dsl == ds_lp_h_b) ds_lp_h_b = (size_t) dsl;
    }
#endif
    if (m_.drafter()) {
        if (ok && cudaMallocHost((void**) &ds_.io_h, ds_io_h_b) != cudaSuccess) ok = false;
        else if (ok) pinned_.push_back(ds_.io_h);
        if (ok && cudaMallocHost((void**) &ds_.lp_h, ds_lp_h_b) != cudaSuccess) ok = false;
        else if (ok) pinned_.push_back(ds_.lp_h);
    }
    draws_.init((int) g_.n_vocab, [this](size_t bytes) {
        bool took = true;
        void* p = alloc(bytes, took);
        if (!took) cudaGetLastError();
        return p;
    });
    // MF40: the Session::init pinned staging pick_h_/io_h_ in pure Blood under BLOOD_MF40_GEMMA4_SESSION_BATCH_ADAPTER_
    // PLANNING (mode 3): pick_h_ = 4 * 32 = 128; io_h_ = kStage * 2 * kBatchRows * 4. When blood Ok, the blood bytes are
    // used (pure Blood output actually consumed); else stock.
    size_t pick_h_b = 4 * 32, io_h_b = (size_t) kStage * 2 * kBatchRows * 4;
#if defined(BLOOD_MF40_GEMMA4_SESSION_BATCH_ADAPTER_PLANNING) && BLOOD_MF40_GEMMA4_SESSION_BATCH_ADAPTER_PLANNING
    if (basalt::core::mf40::blood_mf40_enabled()) {
        auto pkh = basalt::core::mf40::blood_session_init_pick_h((uint64_t) kStage, (uint64_t) kBatchRows, (uint64_t) kRows, (uint64_t) bk::kLogprobStride);
        if (basalt::core::mf40::last_status() == basalt::core::mf40::Mf40Status::Ok && pkh == pick_h_b) pick_h_b = (size_t) pkh;
        auto ioh = basalt::core::mf40::blood_session_init_io_h((uint64_t) kStage, (uint64_t) kBatchRows, (uint64_t) kRows, (uint64_t) bk::kLogprobStride);
        if (basalt::core::mf40::last_status() == basalt::core::mf40::Mf40Status::Ok && ioh == io_h_b) io_h_b = (size_t) ioh;
    }
#endif
    if (ok && cudaMallocHost((void**) &pick_h_, pick_h_b) != cudaSuccess) ok = false;
    else if (ok) pinned_.push_back(pick_h_);
    if (ok && cudaMallocHost((void**) &io_h_, io_h_b) != cudaSuccess) ok = false;
    else if (ok) pinned_.push_back(io_h_);
    for (cudaEvent_t& e : stage_ev_)
        if (ok && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) ok = false;
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the session";
        return false;
    }
    sh_ = std::static_pointer_cast<Shared>(m_.shared().lock());
    if (!sh_) {
        sh_ = std::make_shared<Shared>();
        if (!sh_->init(m_, m_.window_rows(), true, err)) return false;
        sh_->batch.set_slots(m_.sessions());
        m_.shared() = sh_;
    }
    x_ = sh_.get();
    return true;
}

std::unique_ptr<model::ModelSession> make_session(Gemma4Model& model, std::string& err) {
    auto s = std::make_unique<Session>(model);
    if (!s->init(err)) return nullptr;
    return s;
}

}  // namespace basalt::models::gemma4
