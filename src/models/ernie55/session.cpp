// src/models/ernie55/session.cpp - ERNIE-5.5-Flash session: setup of the cards, card switching, the hand-off between them, release and the history buffer.
#include "basalt/core/card_link.hpp"
#include "models/ernie55/session_internal.hpp"
#include "basalt/core/mf60_61_host_checks.hpp"
#include "basalt/core/mf65_ernie55_session_init_card_host.hpp"
#include "basalt/core/mf60_ernie55_session_host.hpp"   // MF60: the ERNIE55 session.cpp host lifecycle/ownership/scheduling in pure Blood

namespace basalt::models::ernie55 {

bool ErnieSession::init(std::string& err) {
    // All-card pure preflight precedes device selection or host/device allocation. Per-card plans below
    // can use Blood; this shared validation is independent of the runtime gate and does not count calls.
    if (g_.n_used<=0||g_.n_used>32||g_.n_vocab<=0||m_.context()<=0||
        g_.n_layers<=0||size_t(g_.n_layers)!=g_.compress_ratios.size()||g_.n_embd<=0||g_.window<=0||
        g_.hca_head_dim<=0||g_.idx_dim<=0||g_.mla_kv_lora<=0||g_.mla_qk_rope<=0||
        g_.mla_kv_lora>INT_MAX-g_.mla_qk_rope) {
        err="ernie55: invalid session cache/dispatch geometry";return false;
    }
    {
        using namespace core::mf65;
        Output expected;
        const uint64_t ctx=uint64_t(m_.context()),win=uint64_t(std::max(g_.window,kHcaWinCap));
        if (!stock(request(Mode::Decode,{kMaxDecodeWindow,uint64_t(g_.n_used)}),expected)||
            !stock(request(Mode::Logits,{kMaxDecodeWindow,uint64_t(g_.n_vocab)}),expected)) {
            err="ernie55: invalid grouped decode or head extent";return false;
        }
        for(int l=0;l<g_.n_layers;++l) {
            const auto in=g_.is_dsa(l)?request(Mode::Dsa,{ctx,dsa_row_bytes(),idx_row_bytes()}):
                request(Mode::Hca,{ctx,win,uint64_t(std::max(1,g_.compress_ratios[size_t(l)])),
                                   hca_row_bytes(),uint64_t(g_.hca_head_dim)});
            if(!stock(in,expected)){err="ernie55: invalid or overflowing cache extent";return false;}
        }
    }
    // MF59 mode 0/1: init_card_count + init_split (blood decides the card count + split when Ok).
    int64_t nc_stock = m_.cards() > 1 ? 2 : 1;
#if defined(BLOOD_MF60_ERNIE55_SESSION_HOST) && BLOOD_MF60_ERNIE55_SESSION_HOST
    if (basalt::core::mf60::blood_mf60_enabled()) {
        auto nc = basalt::core::mf60::blood_init_card_count_validate((uint64_t) m_.cards());
        if (basalt::core::mf60::last_status() == basalt::core::mf60::Mf60Status::Ok) nc_stock = nc;
    }
#endif
    nc_ = (int) nc_stock;
    int64_t split_stock = nc_ > 1;
#if defined(BLOOD_MF60_ERNIE55_SESSION_HOST) && BLOOD_MF60_ERNIE55_SESSION_HOST
    if (basalt::core::mf60::blood_mf60_enabled()) {
        auto sp = basalt::core::mf60::blood_init_split_validate((uint64_t) nc_);
        if (basalt::core::mf60::last_status() == basalt::core::mf60::Mf60Status::Ok) split_stock = sp;
    }
#endif
    split_ = split_stock != 0;
    cut_ = m_.cut();
    dev_ = cs_[(size_t) 0].dev = m_.card_device(0);
    cudaSetDevice(dev_);
    if (split_) {
        cs_[(size_t) 1].dev = m_.card_device(1);
        same_dev_ = cs_[(size_t) 0].dev == cs_[(size_t) 1].dev;
        peer_ = !same_dev_ &&
                core::enable_peer_access_pair(cs_[(size_t) 0].dev, cs_[(size_t) 1].dev) &&
                core::enable_peer_access_pair(cs_[(size_t) 1].dev, cs_[(size_t) 0].dev);
    }
    // One pass per card: the first builds card 0's state in the members, set_card keeps it while the second
    // builds card 1's, and the session is back on card 0 when they are done.
    stride_ = m_.expert_stride();
    if (kernels::native_q8_1_bytes(g_.hca_heads / g_.hca_o_groups * g_.hca_head_dim, 8) !=
        8 * kernels::native_q8_1_bytes(g_.hca_heads / g_.hca_o_groups * g_.hca_head_dim, 1)) {
        err = "ernie55: the q8_1 layout of several columns is not the single-column one repeated";
        return false;
    }
    dec_layout_ = kernels::native_expert_layout(kTypeMXFP4, kTypeMXFP4, g_.n_latent, g_.n_ff_exp, 0.0f);
    dec_layout_.gate_softcap = g_.gate_softcap;
    dec_layout_.up_softcap = g_.up_softcap;
    hca_.resize((size_t) g_.n_layers);
    dsa_.resize((size_t) g_.n_layers);
    win_cap_ = std::max(g_.window, kHcaWinCap);
    const int maxT = kAttRows;
    h_emb_.resize((size_t) maxT * g_.n_embd);
    h_pos_.resize(maxT);
    h_ids_.resize((size_t) kMaxPromptChunk * g_.n_used);
    h_grp_ptr_.resize((size_t) kMaxDecodeWindow * g_.n_used);
    h_grp_start_.resize((size_t) kMaxDecodeWindow * g_.n_used + 1);
    h_ent_dst_.resize((size_t) kMaxDecodeWindow * g_.n_used);
    h_ent_tok_.resize((size_t) kMaxDecodeWindow * g_.n_used);
    if (split_) {   // the cut's pinned bounce where the cards cannot copy peer to peer
        cut_slice_bytes_ = std::min<size_t>((size_t) kCutSliceRows * kHcMult * g_.n_embd * sizeof(float),
                                            (size_t) kMaxPromptChunk * kHcMult * g_.n_embd * sizeof(float));
        if (!ck(cudaHostAlloc((void**) &cut_host_, cut_slice_bytes_, cudaHostAllocDefault), "cut staging", err))
            return false;
    }
    for (int c = 0; c < nc_; ++c) {
        set_card(c);
        if (!init_card(c, err)) return false;
    }
    set_card(0);
    if (!hold_kv_floor(err)) return false;
    if (!ensure_positions(elastic() ? kv_base() : m_.context(), err)) return false;
    if (split_ && !ck(cudaEventCreateWithFlags(&cut_ev_, cudaEventDisableTiming), "cut event", err)) return false;
    return true;
}

// One card's streams, cuBLAS and MMQ context, rope tables, KV caches, forward scratch and graphs, on its own
// device (set_card made it current before the call).
bool ErnieSession::init_card(int card, std::string& err) {
    // Preflight every selected cache allocation and grouped/head extent before opening this card's resources.
    // The owner below uses these exact checked plans even when the Blood gate is dark or unavailable.
    const int64_t ctx=m_.context();
    if (card<0||card>=nc_||ctx<=0||win_cap_<=0||g_.n_layers<=0||
        size_t(g_.n_layers)!=hca_.size()||size_t(g_.n_layers)!=dsa_.size()||
        size_t(g_.n_layers)!=g_.compress_ratios.size()||g_.hca_head_dim<=0||
        g_.mla_kv_lora<=0||g_.mla_qk_rope<=0||g_.mla_kv_lora>INT_MAX-g_.mla_qk_rope||g_.idx_dim<=0) {
        err="ernie55: invalid card cache geometry";return false;
    }
    const size_t hca_row=hca_row_bytes(),dsa_row=dsa_row_bytes(),idx_row=idx_row_bytes();
    core::mf65::Plan decode_plan,head_plan;
    if (!core::mf65::decode(kMaxDecodeWindow,g_.n_used,decode_plan)||
        (card==m_.head_card()&&!core::mf65::logits(kMaxDecodeWindow,g_.n_vocab,head_plan))) {
        err="ernie55: invalid grouped decode or head extent";return false;
    }
    std::vector<core::mf65::Plan> card_cache(size_t(g_.n_layers));
    for(int l=0;l<g_.n_layers;++l) {
        if(m_.card_of(l)!=card)continue;
        auto& p=card_cache[size_t(l)];
        const bool ok=g_.is_dsa(l)?core::mf65::dsa(ctx,dsa_row,idx_row,p):
            core::mf65::hca(ctx,win_cap_,std::max(1,g_.compress_ratios[size_t(l)]),hca_row,g_.hca_head_dim,p);
        if(!ok){err="ernie55: invalid or overflowing cache extent";return false;}
    }
    if (!ck(cudaStreamCreate(&stream_), "stream", err) ||
        !ck(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking), "copy_stream", err) ||
        !ck(cudaStreamCreateWithFlags(&ra_stream_, cudaStreamNonBlocking), "read-ahead stream", err) ||
        !ck(cudaEventCreateWithFlags(&ra_ev_, cudaEventDisableTiming), "read-ahead event", err) ||
        !ck(cudaStreamCreateWithFlags(&ring_stream_, cudaStreamNonBlocking), "ring stream", err))
        return false;
    if (cublasCreate(&cublas_) != CUBLAS_STATUS_SUCCESS) {
        err = "ernie55: cublasCreate failed";
        return false;
    }
    cublasSetStream(cublas_, stream_);
    // a workspace of its own, so the router's GEMM can be captured into the decode windows' graphs
    if (!ck(cudaMalloc(&cublas_ws_, kCublasWorkspace), "cublas workspace", err)) return false;
    cublasSetWorkspace(cublas_, cublas_ws_, kCublasWorkspace);
    // MMQ keeps a context per card: it stands up on the card that is current while it is built
    mmq_own_ = std::make_unique<prefill::mmq::Context>();
    mmq_ = mmq_own_.get();

    hca_rope_ = rope_table_yarn(g_.comp_rope_theta, g_.yarn_factor, g_.yarn_beta_fast, g_.yarn_beta_slow,
                                g_.yarn_orig_ctx);
    dsa_rope_ = rope_table_plain(g_.rope_theta);

    // Allocate KV & compressor state caches for this conversation, each layer's on the card that runs it
    for (int l = 0; l < g_.n_layers; ++l) {
        if (m_.card_of(l) != card) continue;
        if (!g_.is_dsa(l)) {
            auto& s = hca_[(size_t) l];
            auto& p=card_cache[size_t(l)];
            s.win_bytes = size_t(p.first);
            s.comp_bytes = size_t(p.second);
            s.state_bytes = size_t(p.third);
            core::mf65::consume(p);
            if (!ck(cudaMalloc(&s.win_cache, s.win_bytes), "hca win_cache", err) ||
                !ck(cudaMalloc(&s.comp_cache, s.comp_bytes), "hca comp_cache", err) ||
                !ck(cudaMalloc(&s.state_kv, s.state_bytes), "hca state_kv", err) ||
                !ck(cudaMalloc(&s.state_score, s.state_bytes), "hca state_score", err))
                return false;
            cudaMemsetAsync(s.win_cache, 0, s.win_bytes, stream_);
            cudaMemsetAsync(s.comp_cache, 0, s.comp_bytes, stream_);
            cudaMemsetAsync(s.state_kv, 0, s.state_bytes, stream_);
            cudaMemsetAsync(s.state_score, 0, s.state_bytes, stream_);
        } else {
            auto& s = dsa_[(size_t) l];
            auto& p=card_cache[size_t(l)];
            s.kv_bytes = size_t(p.first);
            s.idx_bytes = size_t(p.second);
            core::mf65::consume(p);
            s.kv_ea = std::make_unique<core::ElasticArray>();
            s.idx_ea = std::make_unique<core::ElasticArray>();
            if (!s.kv_ea->open(s.kv_bytes, err, /*step_granules=*/1) ||
                !s.idx_ea->open(s.idx_bytes, err, /*step_granules=*/1)) {
                err = "ernie55: elastic dsa cache open failed: " + err;
                return false;
            }
            s.kv_cache = s.kv_ea->data();
            s.idx_k_cache = s.idx_ea->data();
        }
    }

    // Permanent forward scratch sized for kAttRows (128) rows — attention & dense layer 0 always slice to <= 128
    const int maxT = kAttRows;
    const int H = g_.n_embd;
    const int q_dim_max = std::max(g_.hca_heads * g_.hca_head_dim, g_.mla_heads * (g_.mla_qk_nope + g_.mla_qk_rope));
    const int o_dim_max = std::max({g_.hca_heads * g_.hca_head_dim, g_.mla_heads * g_.mla_v_dim,
                                    g_.mla_heads * g_.mla_kv_lora});
    const int gate_dim_max = std::max(g_.hca_o_groups * g_.hca_o_lora, g_.mla_heads * g_.mla_v_dim);
    const int ff_max = std::max(g_.n_ff, g_.n_ff_exp);
    const int q8_cols_max = std::max({H, gate_dim_max, ff_max, g_.hca_q_lora, g_.n_latent});
    const int max_entries = maxT * g_.n_used;

    if (!dalloc(d_pos_, maxT, "d_pos", err) ||
        !dalloc(d_res_a_, (size_t) maxT * kHcMult * H, "d_res_a", err) ||
        !dalloc(d_res_b_, (size_t) maxT * kHcMult * H, "d_res_b", err) ||
        !dalloc(d_x_in_, (size_t) maxT * std::max(H, (g_.hca_heads / g_.hca_o_groups) * g_.hca_head_dim), "d_x_in", err) ||
        !dalloc(d_x_norm_, (size_t) maxT * H, "d_x_norm", err) ||
        !dalloc(d_sub_out_, (size_t) maxT * H, "d_sub_out", err) ||
        !dalloc(d_mhc_ws_, mhc_workspace_bytes(maxT) / sizeof(float), "d_mhc_ws", err) ||
        !dalloc(d_mhc_coef_, (size_t) maxT * kHcCoef, "d_mhc_coef", err) ||
        !dalloc(d_mhc_cnt_, kMaxDecodeWindow, "d_mhc_cnt", err) ||
        !dalloc(d_qr_, (size_t) maxT * std::max(g_.hca_q_lora, g_.mla_q_lora), "d_qr", err) ||
        !dalloc(d_q_, (size_t) maxT * q_dim_max, "d_q", err) ||
        !dalloc(d_kv_, (size_t) maxT * std::max(g_.hca_head_dim, g_.mla_kv_lora + g_.mla_qk_rope), "d_kv", err) ||
        !dalloc(d_ckv_, (size_t) maxT * g_.hca_head_dim, "d_ckv", err) ||
        !dalloc(d_cscore_, (size_t) maxT * g_.hca_head_dim, "d_cscore", err) ||
        !dalloc(d_attn_o_, (size_t) maxT * o_dim_max, "d_attn_o", err) ||
        !dalloc(d_attn_o2_, (size_t) maxT * o_dim_max, "d_attn_o2", err) ||
        !dalloc(d_gate_, (size_t) maxT * gate_dim_max, "d_gate", err) ||
        !dalloc(d_z_, (size_t) maxT * gate_dim_max, "d_z", err) ||
        !dalloc(d_iq_, (size_t) maxT * g_.idx_heads * g_.idx_dim, "d_iq", err) ||
        !dalloc(d_ik_, (size_t) maxT * g_.idx_dim, "d_ik", err) ||
        !dalloc(d_iw_, (size_t) maxT * g_.idx_heads, "d_iw", err) ||
        !dalloc(d_sel_idx_, (size_t) maxT * (g_.idx_top_k + g_.window), "d_sel_idx", err) ||
        !dalloc(d_idx_scores_, (size_t) kMaxDecodeWindow * (size_t) ctx, "d_idx_scores", err) ||
        !dalloc(d_ff_g_, (size_t) maxT * ff_max, "d_ff_g", err) ||
        !dalloc(d_ff_u_, (size_t) maxT * ff_max, "d_ff_u", err) ||
        !dalloc(d_ff_h_, (size_t) maxT * ff_max, "d_ff_h", err) ||
        !dalloc(d_rlogits_, (size_t) maxT * 2 * g_.n_expert, "d_rlogits", err) ||
        !dalloc(d_exp_ids_, (size_t) max_entries, "d_exp_ids", err) ||
        !dalloc(d_exp_w_, (size_t) max_entries, "d_exp_w", err) ||
        !dalloc(d_x_lat_, (size_t) maxT * g_.n_latent, "d_x_lat", err) ||
        !dalloc(d_lat_sum_, (size_t) maxT * g_.n_latent, "d_lat_sum", err) ||
        !dalloc(d_lat_norm_, (size_t) maxT * g_.n_latent, "d_lat_norm", err) ||
        !dalloc(d_routed_out_, (size_t) maxT * H, "d_routed_out", err) ||
        !dalloc(d_exp_out_, (size_t) max_entries * g_.n_latent, "d_exp_out", err) ||
        !dalloc(d_mmq_bounds_, 2, "d_mmq_bounds", err) ||
        !dalloc(d_mmq_iota_, maxT + kMmqTile, "d_mmq_iota", err) ||
        !dalloc(d_attn_part_, (size_t) kAttnSplitSlots * std::max(g_.hca_heads, g_.mla_heads) * kAttnPartFloats, "d_attn_part", err) ||
        !dalloc(d_attn_qlat_, (size_t) kMaxDecodeWindow * g_.mla_heads * g_.mla_kv_lora, "d_attn_qlat", err) ||
        !dalloc(d_bf16_x_, (size_t) maxT * H, "d_bf16_x", err))
        return false;

    if (!ck(cudaMemset(d_mhc_cnt_, 0, kMaxDecodeWindow * sizeof(unsigned)), "d_mhc_cnt", err)) return false;

    // Quantized activation scratch for both MMVQ (up to 8 cols) and MMQ (up to kAttRows cols)
    const size_t q8_bytes = std::max(kernels::native_q8_1_bytes(q8_cols_max, kMaxDecodeWindow),
                                     prefill::mmq::q8_bytes(maxT, q8_cols_max));
    if (!ck(cudaMalloc(&d_xq_, q8_bytes), "d_xq", err) ||
        !ck(cudaMalloc(&d_xq_lat_, kernels::native_q8_1_bytes(g_.n_latent, kMaxDecodeWindow)), "d_xq_lat", err) ||
        !ck(cudaMalloc(&d_idx_sel_ws_, dsa_indexer_select_workspace_bytes(kMaxDecodeWindow)), "d_idx_sel_ws", err))
        return false;
    hca_attention_split_prepare(m_.cache_fp8());

    // Grouped GPU expert dispatch buffers for Decode (sized for kMaxDecodeWindow * n_used)
    const int dec_entries = int(decode_plan.first);
    core::mf65::consume(decode_plan);
    const size_t exp_scratch = std::max(
        kernels::native_expert_scratch_bytes(dec_entries, g_.n_ff_exp),
        m_.has_stq_layers() ? kernels::exl3_expert_scratch_bytes(dec_entries, g_.n_latent, g_.n_ff_exp) : (size_t) 0);
    if (!ck(cudaMalloc(&d_exp_scratch_, exp_scratch), "d_exp_scratch", err) ||
        !dalloc(d_grp_ptr_, dec_entries, "d_grp_ptr", err) ||
        !dalloc(d_grp_start_, dec_entries + 1, "d_grp_start", err) ||
        !dalloc(d_n_groups_, 1, "d_n_groups", err) ||
        !dalloc(d_ent_dst_, dec_entries, "d_ent_dst", err) ||
        !dalloc(d_ent_tok_, dec_entries, "d_ent_tok", err))
        return false;
    if (m_.has_stq_layers()) {
        if (!ck(cudaMalloc(&d_v8_plan_, (size_t) kMaxV8Words * sizeof(uint32_t)), "d_v8_plan", err) ||
            !ck(cudaMalloc(&d_v8_plan2_, (size_t) kMaxV8Words * sizeof(uint32_t)), "d_v8_plan2", err) ||
            !ck(cudaMalloc(&d_rowptr_, (size_t) kLookupK * sizeof(unsigned long long)), "d_rowptr", err))
            return false;
    }

    // The split decode windows' hand-off: the router's ids and the two words in mapped memory (a layer's graph
    // rings word [0] with its ids, the host's join writes word [1] once the pool's and the second card's rows
    // landed), the window's plan and row pointers in device buffers of their own, so their address never moves
    // between the two graphs of a layer, and the word the read ahead stops at.
    constexpr unsigned kMapped = cudaHostAllocPortable | cudaHostAllocMapped;
    if (!ck(cudaMalloc(&ra_mark_, 2 * sizeof(uint32_t)), "ra_mark", err) ||
        !ck(cudaMemset(ra_mark_, 0, 2 * sizeof(uint32_t)), "ra_mark", err) ||
        !ck(cudaHostAlloc((void**) &h_words_, 64, kMapped), "the doorbell's words", err) ||
        !ck(cudaHostAlloc((void**) &h_ids_dec_, (size_t) kLookupK * sizeof(int32_t), kMapped),
            "the doorbell's ids", err) ||
        !ck(cudaHostGetDevicePointer((void**) &d_words_, h_words_, 0), "the doorbell's words", err) ||
        !ck(cudaHostGetDevicePointer((void**) &d_ids_dec_, h_ids_dec_, 0), "the doorbell's ids", err) ||
        !ck(cudaMalloc(&d_ex_plan_, sizeof(WindowPut)), "d_ex_plan", err) ||
        !ck(cudaMalloc(&d_ex_plan2_, sizeof(WindowPlan)), "d_ex_plan2", err))
        return false;
    h_words_[0] = 0;
    h_words_[1] = 0;
    gx_moe_.assign((size_t) kMaxDecodeWindow * g_.n_layers * 2, nullptr);   // [(rows - 1) * n_layers * 2 + l * 2 + part]
    gx_dense_.assign((size_t) kMaxDecodeWindow, nullptr);                   // the dense prefix, one graph a row count

    prefill::mmq::iota(d_mmq_iota_, maxT + kMmqTile, stream_);

    // the head card's own: the output head's logits, the picks, the row logprobs and the sampler's scratch
    if (card == m_.head_card()) {
        core::mf65::consume(head_plan);
        if (!dalloc(d_logits_, size_t(head_plan.first), "d_logits", err) ||
            !dalloc(d_picks_, kMaxDecodeWindow, "d_picks", err) ||
            !dalloc(d_lp_scratch_, kernels::row_logprobs_scratch_floats(kMaxDecodeWindow, g_.n_vocab),
                    "d_lp_scratch", err) ||
            !dalloc(d_lp_out_, (size_t) kMaxDecodeWindow * kernels::kLogprobStride, "d_lp_out", err))
            return false;
    }

    if (m_.dspark() && card == m_.head_card()) {   // the drafter runs beside the output head
        drafter_ = m_.dspark();
        const int ff=drafter_->feature_floats();
        uint64_t feature_elems=0;
        if(ff<=0||!core::mf6061::mul(kDsparkWindow,uint64_t(ff),feature_elems)||feature_elems>SIZE_MAX/sizeof(float)){err="ernie55: invalid dspark feature allocation";return false;}
        dwin_ = drafter_->open_window();
        if (dwin_ < 0) {
            err = "ernie55: more sessions than dspark windows";
            return false;
        }
        if (!dalloc(d_feat_, (size_t) feature_elems, "d_feat", err))
            return false;
    }

    return ck(cudaStreamSynchronize(stream_), "init sync", err);
}

void ErnieSession::set_card(int to) {
    if (!split_) return;
    if (to == card_) { cudaSetDevice(dev_); return; }
    ring_join();   // no ring thread may read this card's members while they rotate out
    CardState& k = cs_[(size_t) card_];
    CardState& g = cs_[(size_t) to];
#define CARRY(f)                   \
    do {                       \
        std::swap(f##_, k.f);  \
        std::swap(f##_, g.f);  \
    } while (0)
    CARRY(dev);
    CARRY(stream); CARRY(copy_stream); CARRY(ra_stream); CARRY(ra_ev); CARRY(ra_mark); CARRY(ring_stream);
    CARRY(cublas); CARRY(cublas_ws); CARRY(mmq_own); CARRY(mmq); CARRY(loaded_mmq);
    CARRY(hca_rope); CARRY(dsa_rope);
    CARRY(big); CARRY(lent);
    CARRY(ring); CARRY(ring_cap);
    for (int q = 0; q < 2; ++q) {
        std::swap(ring_pos_[q], k.ring_pos[q]);
        std::swap(ring_pos_[q], g.ring_pos[q]);
        std::swap(ring_copied_[q], k.ring_copied[q]);
        std::swap(ring_copied_[q], g.ring_copied[q]);
        std::swap(ring_done_[q], k.ring_done[q]);
        std::swap(ring_done_[q], g.ring_done[q]);
        std::swap(ring_layer_[q], k.ring_layer[q]);
        std::swap(ring_layer_[q], g.ring_layer[q]);
        std::swap(ring_thr_[q], k.ring_thr[q]);
        std::swap(ring_thr_[q], g.ring_thr[q]);
        std::swap(ring_ok_[q], k.ring_ok[q]);
        std::swap(ring_ok_[q], g.ring_ok[q]);
    }
    std::swap(gx_moe_, k.gx_moe);
    std::swap(gx_moe_, g.gx_moe);
    std::swap(gx_dense_, k.gx_dense);
    std::swap(gx_dense_, g.gx_dense);
    for (int q = 0; q < kMaxDecodeWindow; ++q) {
        std::swap(gx_head_[q], k.gx_head[q]);
        std::swap(gx_head_[q], g.gx_head[q]);
    }
    CARRY(h_words); CARRY(d_words); CARRY(h_ids_dec); CARRY(d_ids_dec);
    CARRY(d_x); CARRY(d_rows);
    CARRY(seq_want); CARRY(join_seq);
    std::swap(ra_, k.ra);
    std::swap(ra_, g.ra);
    CARRY(peer_prepared); CARRY(last_mmq_bounds_t);
    CARRY(d_pos); CARRY(d_sel_idx); CARRY(d_exp_ids);
    CARRY(d_mmq_bounds); CARRY(d_mmq_iota);
    CARRY(d_grp_start); CARRY(d_n_groups); CARRY(d_ent_dst); CARRY(d_ent_tok); CARRY(d_grp_ptr);
    CARRY(d_ex_plan); CARRY(d_ex_plan2); CARRY(d_v8_plan); CARRY(d_v8_plan2); CARRY(d_rowptr);
    CARRY(d_res_a); CARRY(d_res_b); CARRY(d_x_in); CARRY(d_x_norm); CARRY(d_sub_out);
    CARRY(d_mhc_ws); CARRY(d_mhc_coef); CARRY(d_mhc_cnt);
    CARRY(d_qr); CARRY(d_q); CARRY(d_kv); CARRY(d_ckv); CARRY(d_cscore);
    CARRY(d_attn_o); CARRY(d_attn_o2); CARRY(d_gate); CARRY(d_z);
    CARRY(d_iq); CARRY(d_ik); CARRY(d_iw); CARRY(d_idx_scores);
    CARRY(d_ff_g); CARRY(d_ff_u); CARRY(d_ff_h); CARRY(d_rlogits); CARRY(d_exp_w);
    CARRY(d_x_lat); CARRY(d_lat_sum); CARRY(d_lat_norm); CARRY(d_routed_out); CARRY(d_exp_out);
    CARRY(d_attn_part); CARRY(d_attn_qlat); CARRY(d_bf16_x);
    CARRY(d_xq); CARRY(d_xq_lat); CARRY(d_exp_scratch); CARRY(d_idx_sel_ws);
    CARRY(d_logits); CARRY(d_lp_scratch); CARRY(d_lp_out); CARRY(d_picks); CARRY(d_hist);
    CARRY(d_bias); CARRY(d_mask); CARRY(d_hist_cap); CARRY(d_feat);
#undef CARRY
    card_ = to;
    cudaSetDevice(dev_);
}

// The rows of card 0's part of a forward at the cut, onto card 1: the mHC stream stands in d_res_a_ there (every
// layer swaps the pair twice, so the live one ends each layer in d_res_a_, and the cut falls on a layer edge).
// Call with card 0 current. Over the peer link where the cards reach each other's memory, copied on card 0's own
// stream and ordered ahead of card 1's next launch by cut_ev_; as a plain copy where both stand on one device
// (--diag-gpu-same); through pinned staging, slice by slice, where they do not reach each other at all.
bool ErnieSession::hand_off(int T, std::string& err) {
    uint64_t bytes_stock=0;
    if(T<0||g_.n_embd<=0||!core::mf6061::handoff_bytes(uint64_t(T),kHcMult,uint64_t(g_.n_embd),bytes_stock)){
        err="ernie55: invalid or overflowing hand_off bytes";return false;
    }
#if defined(BLOOD_MF60_ERNIE55_SESSION_HOST) && BLOOD_MF60_ERNIE55_SESSION_HOST
    if (core::mf60::blood_mf60_enabled()) {
        const auto bytes=core::mf60::blood_hand_off_bytes_validate(uint64_t(T),kHcMult,uint64_t(g_.n_embd));
        if(core::mf60::last_status()==core::mf60::Mf60Status::Ok)bytes_stock=bytes;
    }
#endif
    const size_t bytes=size_t(bytes_stock);
    CardState& o = cs_[(size_t) m_.head_card()];
    // the rows stand in the prompt buffers when the chunk is wide on both cards (open_prompt opened them alike)
    const bool big = big_.ready && big_.own_row_bufs && T > kAttRows;
    const bool big_to = o.big.ready && o.big.own_row_bufs && T > kAttRows;
    const float* from = big ? big_.res_a : d_res_a_;
    float* to = big_to ? o.big.res_a : o.d_res_a;
    // card 0's last layer's host share lands here, on its own card, before its state rotates to the head card:
    // the joiner thread waits on its word, and its read ahead stops at that word too
    if (!join_moe(err)) return false;
    if (ra_stream_ && core::window_sync::host_sync(ra_stream_) != cudaSuccess) {
        err = "ernie55: the read aheads did not stop";
        return false;
    }
    ring_join();   // card 0's ring threads stand down before the state rotates to the head card
    if (peer_ || same_dev_) {
        const cudaError_t ce =
            peer_ ? cudaMemcpyPeerAsync(to, o.dev, from, dev_, bytes, stream_)
                  : cudaMemcpyAsync(to, from, bytes, cudaMemcpyDeviceToDevice, stream_);
        if (ce != cudaSuccess) {
            err = "ernie55: the rows' copy across the cut failed: " + std::string(cudaGetErrorString(ce));
            return false;
        }
        if (cudaEventRecord(cut_ev_, stream_) != cudaSuccess ||
            cudaStreamWaitEvent(o.stream, cut_ev_, 0) != cudaSuccess) {
            err = "ernie55: cannot order the cut's copy ahead of the head card";
            return false;
        }
        after_join();   // the head card's next kernel starts plainly (no PDL edge over the cut)
        return true;
    }
    if (!cut_host_) {
        err = "ernie55: the cut's pinned staging is not there";
        return false;
    }
    core::mf65::Plan slice_plan;
    if (!core::mf65::slices(bytes,cut_slice_bytes_,slice_plan)) {
        err="ernie55: invalid cut staging slice";return false;
    }
    core::mf65::consume(slice_plan);
    for (size_t i=0;i<size_t(slice_plan.first);++i) {
        const size_t off=i*cut_slice_bytes_; // exact ceil plan guarantees off<bytes and no overflow
        const size_t n = std::min(cut_slice_bytes_, bytes - off);
        if (off) {   // the last slice's upload must have read the staging before this slice overwrites it
            const core::OnDevice there(o.dev);
            if (!ck(core::window_sync::host_sync(o.stream), "the cut staging's upload", err)) return false;
        }
        if (!ck(cudaMemcpyAsync(cut_host_, (const uint8_t*) from + off, n, cudaMemcpyDeviceToHost, stream_),
                "the rows' copy to the cut staging", err))
            return false;
        if (!ck(core::window_sync::host_sync(stream_), "the cut staging's read", err))   // whole before card 1 reads it
            return false;
        const core::OnDevice there(o.dev);
        if (!ck(cudaMemcpyAsync((uint8_t*) to + off, cut_host_, n, cudaMemcpyHostToDevice, o.stream),
                "the rows' copy from the cut staging", err))
            return false;
    }
    after_join();
    return true;
}

core::ExpertTier::Reserve ErnieSession::tier_reserve() {
    PromptBufs probe;
    uint64_t home_prompt = 0;
    std::string pe;
    make_prompt_bufs(probe, kHomePromptChunk, pe, &home_prompt);
    // the ring beside the homes is permanent prompt scratch: cards that keep expert homes size it in too
    const uint64_t home_ring = expert_ring_bytes(std::min(kHomeRingExperts, g_.n_expert));
    const ctxp::TierReserve tr = ctxp::plan_tier_reserve(home_prompt, kMmqHeadroom, home_ring);
    core::ExpertTier::Reserve res;
    res.copies = tr.copies;
    res.homes = tr.homes;
    res.beside_homes = tr.beside_homes;
    res.modules = tr.modules;
    return res;
}

model::Result ErnieSession::prepare() {
    EndCall end_call{*this};
    std::string err;
    bool opened_tier = false;
    // Allocate small pinned staging (h_x, h_rows) for every card before any card's ExpertTier pins host RAM.
    for (int c = 0; c < nc_; ++c) {
        set_card(c);
        auto& st = m_.shared_tier(c);
        if (!st.h_x) {   // the card's pinned expert staging belongs to the model: one session allocates it
            const size_t x_bytes = (size_t) kAttRows * (size_t) g_.n_latent * sizeof(float);
            const size_t row_bytes = (size_t) kAttRows * (size_t) g_.n_used * (size_t) g_.n_latent * sizeof(float);
            if (!ck(cudaHostAlloc(&st.h_x, x_bytes, cudaHostAllocMapped | cudaHostAllocPortable), "h_x", err) ||
                !ck(cudaHostAlloc(&st.h_rows, row_bytes, cudaHostAllocMapped | cudaHostAllocPortable), "h_rows",
                    err))
                return {model::Status::Error, err};
        }
        // the decode windows read the pinned rows on the card: the doorbell writes the latent into it, the tier's
        // CPU pool and the second card write the expert rows, and rms_norm_q8_ptrs reads both through these
        if (!ck(cudaHostGetDevicePointer((void**) &d_x_, st.h_x, 0), "h_x on the card", err) ||
            !ck(cudaHostGetDevicePointer((void**) &d_rows_, st.h_rows, 0), "h_rows on the card", err))
            return {model::Status::Error, err};
    }
    std::vector<int> open_cards;
    std::vector<std::shared_ptr<core::ExpertTier>> built;
    std::vector<core::ExpertTier::SplitStage> stages;
    for (int c = 0; c < nc_; ++c) {
        set_card(c);
        auto& st = m_.shared_tier(c);
        if (st.tier) continue;   // a second session runs on the card's tier that the first one opened
        open_cards.push_back(c);
        built.push_back(std::make_shared<core::ExpertTier>(m_.tier_spec(c)));
        stages.push_back({built.back().get(), tier_reserve(), st.h_rows, m_.card_device(c)});
    }
    if (!stages.empty()) {
        core::LoadPlan* lp = m_.planning();
        core::LoadPlan local_lp;
        if (!core::ExpertTier::open_split(stages, lp ? *lp : local_lp, err)) return {model::Status::Error, err};
        for (size_t i = 0; i < open_cards.size(); ++i) m_.shared_tier(open_cards[i]).tier = std::move(built[i]);
        opened_tier = true;
    }
    set_card(0);
    if (opened_tier && elastic())
        core::log_elastic_kv_ceiling(kv_ceiling_total(), m_.sessions(), (int64_t) m_.sessions() * m_.context(),
                                     stride_ > 0 ? (int64_t) (prompt_floor_bytes() / stride_) : 0);
    return {};
}

int ErnieSession::max_window() const {
    // MF60 mode 2: max_window (blood decides the max window when Ok).
    int64_t mw_stock = (m_.flags().spec < 2) ? 1 : std::clamp(m_.flags().spec, 1, kMaxDecodeWindow);
#if defined(BLOOD_MF60_ERNIE55_SESSION_HOST) && BLOOD_MF60_ERNIE55_SESSION_HOST
    if (m_.flags().spec>=0 && basalt::core::mf60::blood_mf60_enabled()) {
        auto mw = basalt::core::mf60::blood_max_window_validate((uint64_t) m_.flags().spec, (uint64_t) kMaxDecodeWindow);
        if (basalt::core::mf60::last_status() == basalt::core::mf60::Mf60Status::Ok) mw_stock = mw;
    }
#endif
    return (int) mw_stock;
}

int ErnieSession::window_limit(int64_t pos) const {
    // MF60 mode 3: window_limit (blood decides the window limit when Ok).
    if (max_window() <= 1) return 0;
    const int ratio = hca_ratio();
    if(ratio<=0)return 0;
    int64_t wl_stock = (ratio - (int64_t)(pos % ratio) < kMaxDecodeWindow) ? (ratio - (int64_t)(pos % ratio)) : 0;
#if defined(BLOOD_MF60_ERNIE55_SESSION_HOST) && BLOOD_MF60_ERNIE55_SESSION_HOST
    if (pos>=0 && basalt::core::mf60::blood_mf60_enabled()) {
        auto wl = basalt::core::mf60::blood_window_limit_validate(0, (uint64_t) ratio, (uint64_t) pos,
                                                                   (uint64_t) kMaxDecodeWindow);
        if (basalt::core::mf60::last_status() == basalt::core::mf60::Mf60Status::Ok) wl_stock = wl;
    }
#endif
    return (int) wl_stock;
}

void ErnieSession::release() {
    release_prompt();   // each card's prompt buffers, ring and tier lend, on that card
    // the joiner thread reads the pending layer's tier, stream and word: ended, and every pending join landed,
    // before the cards' streams and the windows' graphs go away
    std::string ignore;
    join_moe(ignore);
    if (joiner_.joinable()) {
        {
            std::lock_guard<std::mutex> g(jm_);
            jstop_ = true;
        }
        jcv_.notify_one();
        joiner_.join();
    }
    close_split_shares();
    close_stq_peers();
    for (int c = 0; c < nc_; ++c) {
        set_card(c);   // the card's state stands in the members, its device is current
        ring_close();  // belt and braces: the ring and its threads die before the streams they use
        if (ra_stream_) cudaStreamSynchronize(ra_stream_);   // no read ahead may outlive its mark
        for (cudaGraphExec_t& ex : gx_moe_)
            if (ex) { cudaGraphExecDestroy(ex); ex = nullptr; }
        for (cudaGraphExec_t& ex : gx_dense_)
            if (ex) { cudaGraphExecDestroy(ex); ex = nullptr; }
        for (cudaGraphExec_t& ex : gx_head_)
            if (ex) { cudaGraphExecDestroy(ex); ex = nullptr; }
        dfree(d_pos_); dfree(d_res_a_); dfree(d_res_b_); dfree(d_x_in_); dfree(d_x_norm_); dfree(d_sub_out_);
        dfree(d_mhc_ws_); dfree(d_mhc_coef_); dfree(d_mhc_cnt_); dfree(d_qr_); dfree(d_q_); dfree(d_kv_);
        dfree(d_ckv_); dfree(d_cscore_);
        dfree(d_attn_o_); dfree(d_attn_o2_); dfree(d_gate_); dfree(d_z_); dfree(d_iq_); dfree(d_ik_); dfree(d_iw_);
        dfree(d_sel_idx_); dfree(d_idx_scores_); dfree(d_idx_sel_ws_); dfree(d_ff_g_); dfree(d_ff_u_); dfree(d_ff_h_);
        dfree(d_rlogits_); dfree(d_exp_ids_);
        dfree(d_exp_w_); dfree(d_x_lat_); dfree(d_lat_sum_); dfree(d_lat_norm_); dfree(d_routed_out_);
        dfree(d_exp_out_);
        dfree(d_logits_); dfree(d_picks_); dfree(d_lp_scratch_); dfree(d_lp_out_); dfree(d_mmq_bounds_);
        dfree(d_mmq_iota_);
        dfree(d_bias_); dfree(d_resample_bias_); dfree(d_mask_); dfree(d_hist_); d_hist_cap_ = 0;
        dfree(d_attn_part_); dfree(d_attn_qlat_); dfree(d_bf16_x_);
        dfree(d_xq_); dfree(d_xq_lat_); dfree(d_exp_scratch_); dfree(d_grp_ptr_); dfree(d_grp_start_);
        dfree(d_n_groups_);
        dfree(d_ent_dst_); dfree(d_ent_tok_); dfree(d_feat_);
        dfree(ra_mark_); dfree(d_ex_plan_); dfree(d_ex_plan2_);
        dfree(d_v8_plan_); dfree(d_v8_plan2_); dfree(d_rowptr_);
        // the doorbell's mapped staging (d_words_ and d_ids_dec_ are its device mirrors, d_x_ and d_rows_ the
        // model's SharedTier staging as this card addresses them: the model frees those)
        if (h_words_) { cudaFreeHost(h_words_); h_words_ = nullptr; }
        d_words_ = nullptr;
        if (h_ids_dec_) { cudaFreeHost(h_ids_dec_); h_ids_dec_ = nullptr; }
        d_ids_dec_ = nullptr;
        d_x_ = nullptr;
        d_rows_ = nullptr;
        ra_.clear();
        gx_moe_.clear();
        gx_dense_.clear();
        mmq_own_.reset();
        mmq_ = nullptr;
        loaded_mmq_.clear();
        if (cublas_) { cublasDestroy(cublas_); cublas_ = nullptr; }
        if (cublas_ws_) { cudaFree(cublas_ws_); cublas_ws_ = nullptr; }
        if (copy_stream_) { cudaStreamDestroy(copy_stream_); copy_stream_ = nullptr; }
        if (ring_stream_) { cudaStreamDestroy(ring_stream_); ring_stream_ = nullptr; }
        if (ra_ev_) { cudaEventDestroy(ra_ev_); ra_ev_ = nullptr; }
        if (ra_stream_) { cudaStreamDestroy(ra_stream_); ra_stream_ = nullptr; }
        if (stream_) { cudaStreamDestroy(stream_); stream_ = nullptr; }
    }
    set_card(0);
    if (cut_ev_) { cudaEventDestroy(cut_ev_); cut_ev_ = nullptr; }
    // the caches: each layer's buffers stand on the card that runs the layer
    for (auto& s : hca_) {
        const core::OnDevice here(m_.card_device(m_.card_of((int) (&s - hca_.data()))));
        dfree(s.win_cache); dfree(s.comp_cache); dfree(s.state_kv); dfree(s.state_score);
    }
    for (auto& s : dsa_) {
        const core::OnDevice here(m_.card_device(m_.card_of((int) (&s - dsa_.data()))));
        s.kv_ea.reset();
        s.idx_ea.reset();
        s.kv_cache = nullptr;
        s.idx_k_cache = nullptr;
    }
    if (cpu_rows_) { cudaFreeHost(cpu_rows_); cpu_rows_ = nullptr; }
    if (cpu_x_) { cudaFreeHost(cpu_x_); cpu_x_ = nullptr; }
    if (cpu_act_) { platform::free_aligned(cpu_act_); cpu_act_ = nullptr; }
    file_reader_.shutdown();
    for (int i = 0; i < 2; ++i) {
        if (file_bounce_[i]) { cudaFreeHost(file_bounce_[i]); file_bounce_[i] = nullptr; }
    }
    if (h_stage_pos_) { cudaFreeHost(h_stage_pos_); h_stage_pos_ = nullptr; }
    if (h_stage_emb_) { cudaFreeHost(h_stage_emb_); h_stage_emb_ = nullptr; }
    if (cut_host_) { cudaFreeHost(cut_host_); cut_host_ = nullptr; }
}

bool ErnieSession::device_bias(float*& dev, const float* host, std::string& err) {
    core::mf65::Plan p;
    if (!core::mf65::bias(g_.n_vocab,p)) {err="ernie55: invalid bias extent";return false;}
    const size_t bytes=size_t(p.first);
    core::mf65::consume(p);
    if (!dev && !ck(cudaMalloc(&dev, bytes), "logit bias", err)) return false;
    return ck(cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, stream_), "logit bias copy", err);
}

bool ErnieSession::device_mask(uint32_t*& dev, const uint32_t* host, std::string& err) {
    core::mf65::Plan p;
    if (!core::mf65::mask(g_.n_vocab,p)) {err="ernie55: invalid mask extent";return false;}
    const size_t bytes=size_t(p.first);
    core::mf65::consume(p);
    if (!dev && !ck(cudaMalloc(&dev, bytes), "grammar mask", err)) return false;
    return ck(cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, stream_), "grammar mask copy", err);
}

bool ErnieSession::ensure_hist(size_t elems, std::string& err) {
    uint64_t cap_stock=0;
    if(!core::mf6061::history_cap(elems,d_hist_cap_,cap_stock)){
        err="ernie55: invalid or overflowing history allocation";return false;
    }
#if defined(BLOOD_MF60_ERNIE55_SESSION_HOST) && BLOOD_MF60_ERNIE55_SESSION_HOST
    if(core::mf60::blood_mf60_enabled()){
        const auto cap=core::mf60::blood_ensure_hist_validate(elems,d_hist_cap_);
        if(core::mf60::last_status()==core::mf60::Mf60Status::Ok)cap_stock=uint64_t(cap);
    }
#endif
    if(cap_stock==0)return true;
    const size_t cap=size_t(cap_stock);
    int32_t* next = nullptr;
    if (!ck(cudaMalloc(&next, cap * sizeof(int32_t)), "history", err)) return false;
    dfree(d_hist_);
    d_hist_ = next;
    d_hist_cap_ = cap;
    return true;
}

bool ErnieSession::flush_features(int64_t upto, std::string& err) {
    if (!drafter_ || feat_n_ <= 0) return true;
    if(feat_n_>kDsparkWindow){err="ernie55: feature staging extent invalid";return false;}
    const ToCard head{*this, m_.head_card()};   // the tap's rows and the drafter's stream stand on the head card
    // MF60 mode 5: flush_features (blood decides the feature flush q when Ok).
    int64_t q_stock = core::mf6061::flush_count(upto,feat_pos0_,feat_n_);
#if defined(BLOOD_MF60_ERNIE55_SESSION_HOST) && BLOOD_MF60_ERNIE55_SESSION_HOST
    if (upto>=0 && feat_pos0_>=0 && basalt::core::mf60::blood_mf60_enabled()) {
        auto q = basalt::core::mf60::blood_flush_features_validate(1, 0, (uint64_t) upto, (uint64_t) feat_pos0_,
                                                                    (uint64_t) feat_n_);
        if (basalt::core::mf60::last_status() == basalt::core::mf60::Mf60Status::Ok) q_stock = q;
    }
#endif
    feat_n_ = 0;
    if (q_stock <= 0) return true;
    return drafter_->inject_device(dwin_, feat_pos0_, (int) q_stock, d_feat_, stream_, err);
}

std::unique_ptr<model::ModelSession> make_session(ErnieModel& model, std::string& err) {
    auto s = std::make_unique<ErnieSession>(model);
    if (!s->init(err)) return nullptr;
    return s;
}

}  // namespace basalt::models::ernie55
