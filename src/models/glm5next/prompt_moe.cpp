// src/models/glm5next/prompt_moe.cpp - see prompt_moe.hpp.
//
// One layer: the host groups the chunk's pairs by expert (the router's ids are on the host already, the tier's lookups
// need them there too), hands the second card its share first so it works while the main card's launches go out, then
// stages the main card's experts kPromptStageExperts at a time on a copy stream - a set's copies run while the set
// before it multiplies - and the products of each set run over all of its rows. The rows land in one block, the main
// card's first and the second card's after them, and one kernel sums each token's picks in k order.
#include "models/glm5next/prompt_moe.hpp"
#include "basalt/core/mf59_glm5next_prompt_moe_host.hpp"
#include "basalt/core/glm_ring_route.hpp"
#include "basalt/core/mf59_checked_math.hpp"   // MF59: the GLM5Next prompt_moe.cpp host lifecycle/scheduling/dispatch in pure Blood

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/prefill/peer_share.hpp"

#include "models/glm5next/kernels/expert_sum.hpp"
#include "models/glm5next/model.hpp"
#include "models/glm5next/prefill_plan.hpp"

#include <algorithm>
#include <numeric>

namespace basalt::models::glm5next {

namespace {

namespace mmq = basalt::prefill::mmq;
namespace math = basalt::core::mf59::checked;

// The bytes the products read past the last staged expert: a matrix whose rows are not whole 256-value tiles is read on
// to the next tile (zeros there, as a stray scale could be a NaN).
size_t read_past(const Pack& p) {
    size_t past = 16;
    for (const ExpertLayer& e : p.experts) {
        if (!e.blob_bytes) continue;
        past = std::max(past, mmq::read_past_bytes(e.gu_type, p.geo.n_embd));
        past = std::max(past, mmq::read_past_bytes(e.d_type, p.geo.n_ff_exp));
    }
    return past;
}

}  // namespace

uint64_t prompt_stage_stride(const Pack& p) {
    // every layer's experts share the staging, and the products step from one expert to the next in whole blocks of
    // their own format, so the stride is a multiple of every format's block (and 16 bytes) and covers the largest blob
    uint64_t unit = 16, blob = 0;
    for (const ExpertLayer& e : p.experts) {
        if (!e.blob_bytes) continue;
        for (int t : {e.gu_type, e.d_type}) {
            if (t < 0 || t >= GGML_TYPE_COUNT) return 0;
            uint64_t block=ggml_type_size((ggml_type)t);
            if (!block || !math::mul(unit/std::gcd(unit,block),block,unit)) return 0;
        }
        blob = std::max<uint64_t>(blob, e.blob_bytes);
    }
    uint64_t stride_stock=0;
    if (!math::stride(unit,blob,stride_stock)) return 0;
#if defined(BLOOD_MF59_GLM5NEXT_PROMPT_MOE_HOST) && BLOOD_MF59_GLM5NEXT_PROMPT_MOE_HOST
    if (basalt::core::mf59::blood_mf59_enabled()) {
        auto stride = basalt::core::mf59::blood_prompt_stage_stride_validate(unit, blob);
        if (basalt::core::mf59::last_status() == basalt::core::mf59::Mf59Status::Ok) stride_stock = stride;
    }
#endif
    return stride_stock;
}

bool prompt_moe_usable(const Pack& p) {
    if (!mmq::built()) return false;
    bool any = false;
    bool fits_all = true, up_type_match_all = true, up_off_match_all = true;
    for (const ExpertLayer& e : p.experts) {
        if (!e.blob_bytes) continue;
        if (!mmq::fits(e.gu_type, 2 * (int64_t) p.geo.n_ff_exp) || !mmq::fits(e.d_type, p.geo.n_embd)) { fits_all = false; break; }
        const kernels::NativeExpertLayout L =
            kernels::native_expert_layout(e.gu_type, e.d_type, p.geo.n_embd, p.geo.n_ff_exp);
        // the gate/up product reads the gate rows and the up rows as one [2 n_ff, n_embd] matrix
        if (L.up_type != L.gu_type || L.up_off != (size_t) p.geo.n_ff_exp * L.gu_row) { up_type_match_all = false; up_off_match_all = false; break; }
        any = true;
    }
    bool stock = any && fits_all && up_type_match_all && up_off_match_all && p.geo.n_used <= kMaxExpertsPerToken;
#if defined(BLOOD_MF59_GLM5NEXT_PROMPT_MOE_HOST) && BLOOD_MF59_GLM5NEXT_PROMPT_MOE_HOST
    if (basalt::core::mf59::blood_mf59_enabled()) {
        auto u = basalt::core::mf59::blood_prompt_moe_usable_validate(1, any ? 1 : 0, fits_all ? 1 : 0,
                                                                      up_type_match_all ? 1 : 0, up_off_match_all ? 1 : 0,
                                                                      p.geo.n_used <= kMaxExpertsPerToken ? 1 : 0);
        if (basalt::core::mf59::last_status() == basalt::core::mf59::Mf59Status::Ok) stock = (u == 1);
    }
#endif
    if (!stock) return false;
    const auto stride=prompt_stage_stride(p);
    uint64_t stage,total;
    const uint64_t ptrs=2ull*((uint64_t)kPromptStageExperts*sizeof(void*)+256);
    return stride && math::mul(kPromptStageExperts,stride,stage) && math::add(stage,read_past(p),stage) &&
           math::fixed(stage,ptrs,kPromptStages,kPromptStageExperts,total);
}

uint64_t prompt_moe_fixed_bytes(const Pack& p) {
    if (!prompt_moe_usable(p)) return 0;
    uint64_t stage=0;
    if (!math::mul(kPromptStageExperts,prompt_stage_stride(p),stage) || !math::add(stage,read_past(p),stage)) return 0;
    const uint64_t ptrs = 2ull * ((uint64_t) kPromptStageExperts * sizeof(void*) + 256);
    uint64_t bytes_stock=0;
    if (!math::fixed(stage,ptrs,kPromptStages,kPromptStageExperts,bytes_stock)) return 0;
#if defined(BLOOD_MF59_GLM5NEXT_PROMPT_MOE_HOST) && BLOOD_MF59_GLM5NEXT_PROMPT_MOE_HOST
    if (basalt::core::mf59::blood_mf59_enabled()) {
        auto bytes = basalt::core::mf59::blood_prompt_moe_fixed_bytes_validate(1, stage, ptrs, kPromptStages,
                                                                               kPromptStageExperts);
        if (basalt::core::mf59::last_status() == basalt::core::mf59::Mf59Status::Ok) bytes_stock = bytes;
    }
#endif
    return bytes_stock;
}

PromptMoe::~PromptMoe() {
    close_ring();
    if (copy_) cudaStreamSynchronize(copy_);
    if (ids_stream_) cudaStreamSynchronize(ids_stream_);
    for (Stage& b : stage_) {
        if (b.blobs) cudaFree(b.blobs);
        if (b.bounds) cudaFree(b.bounds);
        if (b.host) cudaFreeHost(b.host);
        if (b.w_gu) cudaFree(b.w_gu);
        if (b.w_d) cudaFree(b.w_d);
        if (b.w_gu_h) cudaFreeHost(b.w_gu_h);
        if (b.w_d_h) cudaFreeHost(b.w_d_h);
        if (b.copied) cudaEventDestroy(b.copied);
        if (b.done) cudaEventDestroy(b.done);
    }
    if (tok_pin_) cudaFreeHost(tok_pin_);
    if (map_pin_) cudaFreeHost(map_pin_);
    if (host_done_) cudaEventDestroy(host_done_);
    if (ids_ready_) cudaEventDestroy(ids_ready_);
    if (ids_done_) cudaEventDestroy(ids_done_);
    if (ids_stream_) cudaStreamDestroy(ids_stream_);
    if (copy_) cudaStreamDestroy(copy_);
}

bool PromptMoe::init(std::string& err) {
    const Pack& p = m_.pack();
    const Geometry& g = m_.geo();
    stride_ = prompt_stage_stride(p);
    const size_t past = read_past(p);
    uint64_t stage_bytes=0;
    if (!stride_ || !math::mul(kPromptStageExperts,stride_,stage_bytes) || !math::add(stage_bytes,past,stage_bytes)) {
        err="glm5next: invalid prompt expert staging size"; return false;
    }
    const size_t pairs = (size_t) prefillp::kMaxChunk * g.n_used;
    const size_t ptr_bytes = (size_t) kPromptStageExperts * sizeof(void*);
    bool ok = cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) == cudaSuccess &&
              cudaStreamCreateWithFlags(&ids_stream_, cudaStreamNonBlocking) == cudaSuccess &&
              cudaEventCreateWithFlags(&ids_ready_, cudaEventDisableTiming) == cudaSuccess &&
              cudaEventCreateWithFlags(&ids_done_, cudaEventDisableTiming) == cudaSuccess &&
              cudaEventCreateWithFlags(&host_done_, cudaEventDisableTiming) == cudaSuccess &&
              cudaHostAlloc((void**) &tok_pin_, pairs * 4, cudaHostAllocDefault) == cudaSuccess &&
              cudaHostAlloc((void**) &map_pin_, pairs * 4, cudaHostAllocDefault) == cudaSuccess;
    if (ok) cudaEventRecord(host_done_, stream_);
    for (Stage& b : stage_) {
        ok = ok && cudaMalloc((void**) &b.blobs, stage_bytes) == cudaSuccess &&
             cudaMemset(b.blobs + kPromptStageExperts * stride_, 0, past) == cudaSuccess &&
             cudaMalloc((void**) &b.bounds, (kPromptStageExperts + 1) * 4) == cudaSuccess &&
             cudaHostAlloc((void**) &b.host, (kPromptStageExperts + 1) * 4, cudaHostAllocDefault) == cudaSuccess &&
             cudaMalloc((void**) &b.w_gu, ptr_bytes) == cudaSuccess &&
             cudaMalloc((void**) &b.w_d, ptr_bytes) == cudaSuccess &&
             cudaHostAlloc((void**) &b.w_gu_h, ptr_bytes, cudaHostAllocDefault) == cudaSuccess &&
             cudaHostAlloc((void**) &b.w_d_h, ptr_bytes, cudaHostAllocDefault) == cudaSuccess &&
             cudaEventCreateWithFlags(&b.copied, cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&b.done, cudaEventDisableTiming) == cudaSuccess;
        if (ok) cudaEventRecord(b.done, stream_);
    }
    if (!ok) {
        cudaGetLastError();
        err = "glm5next: out of memory for the prompt path's expert staging";
        return false;
    }
    // Every tile the products may pick, on each card that runs them: a tile readied at its first launch would wait for
    // the expert copies queued on the card.
    std::vector<std::pair<int, int64_t>> tiles;
    for (const ExpertLayer& e : p.experts) {
        if (!e.blob_bytes) continue;
        for (const auto& t : {std::make_pair(e.gu_type, 2 * (int64_t) g.n_ff_exp), std::make_pair(e.d_type, (int64_t) g.n_embd)})
            if (std::find(tiles.begin(), tiles.end(), t) == tiles.end()) tiles.push_back(t);
    }
    for (const auto& [t, rows] : tiles) mmq::load(t, rows);
    if (core::ExpertTier* tier = m_.tier(); tier && tier->peer_share())
        for (const auto& pe : tier->peers()) {
            const core::OnDevice od(pe->device());
            for (const auto& [t, rows] : tiles) mmq::load(t, rows);
        }
    return cudaDeviceSynchronize() == cudaSuccess;
}

PromptMoe::Need PromptMoe::rows_for(int tokens) const {
    const Geometry& g = m_.geo();
    Need n{};
    if (tokens <= 0 || tokens > prefillp::kMaxChunk || g.n_used <= 0 || g.n_used > kMaxExpertsPerToken ||
        g.n_embd <= 0 || g.n_ff_exp <= 0) return n;
    const uint64_t T=(uint64_t)tokens; uint64_t P;
    if (!math::mul(T,g.n_used,P) || !math::rows(T,g.n_used,g.n_embd,n.rows)) return n;
    n.map = P;
    n.ident = P + prefillp::kPromptTile;
    n.tok = P;
    n.gu = T * 2ull * (uint64_t) g.n_ff_exp;
    n.h = T * (uint64_t) g.n_ff_exp;
    n.xq_tok = (mmq::q8_bytes((int64_t) T, g.n_embd) + 3) / 4;
    n.xq1 = (mmq::q8_bytes((int64_t) T, g.n_embd) + 3) / 4;
    n.xq2 = (mmq::q8_bytes((int64_t) T, g.n_ff_exp) + 3) / 4;
#if defined(BLOOD_MF59_GLM5NEXT_PROMPT_MOE_HOST) && BLOOD_MF59_GLM5NEXT_PROMPT_MOE_HOST
    if (basalt::core::mf59::blood_mf59_enabled()) {
        auto rows = basalt::core::mf59::blood_prompt_moe_rows_validate(T, (uint64_t) g.n_used, (uint64_t) g.n_embd);
        if (basalt::core::mf59::last_status() == basalt::core::mf59::Mf59Status::Ok) n.rows = rows;
    }
#endif
    n.valid=true;
    return n;
}

bool PromptMoe::start_ids(const int32_t* d_ids, int32_t* h_ids, int T, std::string& err) {
    const size_t bytes = (size_t) T * (size_t) m_.geo().n_used * sizeof(int32_t);
    if (cudaEventRecord(ids_ready_, stream_) != cudaSuccess ||
        cudaStreamWaitEvent(ids_stream_, ids_ready_, 0) != cudaSuccess ||
        cudaMemcpyAsync(h_ids, d_ids, bytes, cudaMemcpyDeviceToHost, ids_stream_) != cudaSuccess ||
        cudaEventRecord(ids_done_, ids_stream_) != cudaSuccess) {
        err = std::string("glm5next prompt: router ids copy: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

bool PromptMoe::wait_ids(std::string& err) {
    if (cudaEventSynchronize(ids_done_) != cudaSuccess) {
        err = std::string("glm5next prompt: router ids wait: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

void PromptMoe::group_pairs(int T, const int32_t* ids) {
    const int K = m_.geo().n_used, NE = m_.geo().n_expert, P = T * K;
    start_.assign((size_t) NE + 1, 0);
    for (int p = 0; p < P; ++p)
        if (ids[p] >= 0) ++start_[(size_t) ids[p] + 1];
    for (int e = 0; e < NE; ++e) start_[(size_t) e + 1] += start_[(size_t) e];
    fill_.assign(start_.begin(), start_.end() - 1);
    pairs_.resize((size_t) P);
    for (int p = 0; p < P; ++p) {
        map_pin_[p] = -1;
        if (ids[p] >= 0) pairs_[(size_t) fill_[(size_t) ids[p]]++] = p;
    }
}

bool PromptMoe::start_peer(int il, int T, const float* x, const std::vector<int>& experts, int64_t& at, float clamp,
                           std::string& err) {
    if (experts.empty()) return true;
    const Geometry& g = m_.geo();
    const int K = g.n_used, F = g.n_ff_exp;
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    core::ExpertTier* tier = m_.tier();
    peer_tok_.resize(experts.size());
    std::vector<prefill::PeerShare::Expert> ex;
    ex.reserve(experts.size());
    const int64_t first = at;
    for (size_t j = 0; j < experts.size(); ++j) {
        const int e = experts[j];
        const core::ExpertTier::Source src = tier->locate(il, e);
        std::vector<int32_t>& tk = peer_tok_[j];
        tk.clear();
        for (int32_t i = start_[(size_t) e]; i < start_[(size_t) e + 1]; ++i) {
            tk.push_back(pairs_[(size_t) i] / K);
            map_pin_[pairs_[(size_t) i]] = (int32_t) at++;
        }
        prefill::PeerShare::Expert x1;
        x1.blob = src.peer ? src.peer : src.pinned;
        if (!x1.blob) x1.blob = tier->host_blob(il, e);
        if (!x1.blob) {
            err = "glm5next prompt: expert " + std::to_string(e) + " of layer " + std::to_string(il) + " has no peer or host copy";
            return false;
        }
        x1.on_peer = src.peer != nullptr;
        x1.tok = tk.data();
        x1.n = (int) tk.size();
        ex.push_back(x1);
    }
    prefill::PeerShare::Layer sl;
    sl.gu_type = el.gu_type;
    sl.d_type = el.d_type;
    sl.blob_bytes = el.blob_bytes;
    sl.stride = stride_;
    sl.gu_stride = stride_;
    sl.down_off = m_.expert_layout(il).down_off;
    sl.d_stride = stride_;
    const bool nvfp4 = el.gu_type == GGML_TYPE_NVFP4;
    const int d_type = el.d_type;
    const size_t stride = stride_, tail_off = el.blob_bytes - kernels::cpu::kNvfp4Tail;
    if ((F % 4) == 0) {
        sl.act_quant = [F, clamp, nvfp4, d_type, stride, tail_off](
                           const float* gu, void* hq, const prefill::PeerShare::Launch& l, void* stream) {
            mmq::ClampedTails tails;
            if (nvfp4) {
                tails.blobs = l.stage + stride * (size_t) l.q0;
                tails.stride = stride;
                tails.tail_off = tail_off;
                tails.bounds = l.bounds;
                tails.n = l.n;
            }
            mmq::swiglu_clamped_quantize(gu, nullptr, hq, d_type, l.rows, F, clamp, stream,
                                         nvfp4 ? &tails : nullptr, /*exact_exp=*/clamp <= 0.f);
        };
    } else {
        sl.act = [F, clamp, nvfp4, stride, tail_off](const float* gu, float* h, const prefill::PeerShare::Launch& l,
                                                     void* stream) {
            if (nvfp4 && clamp <= 0.f) {
                mmq::SwigluForm form;
                form.tail_stride = stride;
                mmq::swiglu(gu, h, l.rows, F, /*interleaved=*/false, stream,
                            reinterpret_cast<const float*>(l.stage + stride * (size_t) l.q0 + tail_off), l.bounds, l.n,
                            form);
            } else if (clamp > 0.f) {
                kernels::swiglu_clamped(gu, gu + F, clamp, h, l.rows, F, 2 * (int64_t) F, stream);
            } else {
                kernels::swiglu_scaled(gu, gu + F, nullptr, nullptr, h, l.rows, F, 2 * (int64_t) F, stream);
            }
        };
    }
    return tier->share_for(il)->run(sl, x, T, ex, rows_ + (size_t) first * g.n_embd, stream_, err);
}

bool PromptMoe::routed(int il, int T, const float* x, const int32_t* ids, const float* w, float clamp, float* out,
                       std::string& err) {
    const Geometry& g = m_.geo();
    const int K = g.n_used, NE = g.n_expert;
    if (T <= 0 || T > cap_ || T > prefillp::kMaxChunk || K <= 0 || K > kMaxExpertsPerToken || NE < K ||
        il < 0 || il >= g.n_model_layers() || !m_.has_experts(il) || !ids) {
        err = "glm5next prompt: a chunk wider than its buffers";
        return false;
    }
    for (int p = 0; p < T * K; ++p)
        if (ids[p] >= NE) {
            err = "glm5next prompt: the router returned expert " + std::to_string(ids[p]);
            return false;
        }
    cudaEventSynchronize(host_done_);
    group_pairs(T, ids);
    if (ring_on()) return routed_ring(il, T, x, ids, w, clamp, out, err);
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    core::ExpertTier* tier = m_.tier();
    auto n_rows = [&](int e) { return (int64_t) (start_[(size_t) e + 1] - start_[(size_t) e]); };

    // Who computes what: the second card its own experts, and the RAM ones it reads over its own link where that
    // prices lower (taken from the top ids down, while the main card walks up); the main card the rest.
    prefill::PeerShare* share = tier->share_for(il);
    std::vector<int> main_e, peer_e;
    {
        std::vector<int> ram;
        int64_t main_rows = 0, peer_rows = 0;
        double main_bytes = 0;
        for (int e = 0; e < NE; ++e) {
            if (!n_rows(e)) continue;
            const core::ExpertTier::Source src = tier->locate(il, e);
            if (share && src.peer) {
                peer_e.push_back(e);
                peer_rows += n_rows(e);
            } else if (share && src.pinned) {
                ram.push_back(e);
            } else {
                main_e.push_back(e);
                main_rows += n_rows(e);
                if (!src.dev) main_bytes += (double) el.blob_bytes;
            }
        }
        std::reverse(ram.begin(), ram.end());
        int take = 0;
        if (share && !ram.empty()) {
            std::vector<int64_t> rr;
            for (int e : ram) rr.push_back(n_rows(e));
            take = tier->peer_take(il, rr, main_rows, main_bytes, peer_rows, 0, 0.0);
        }
        peer_e.insert(peer_e.end(), ram.begin(), ram.begin() + take);
        for (size_t i = (size_t) take; i < ram.size(); ++i) main_e.push_back(ram[i]);
        std::sort(main_e.begin(), main_e.end());
    }

    // the main card's rows first, launch after launch; the second card's after them
    int64_t at = 0;
    for (int e : main_e)
        for (int32_t i = start_[(size_t) e]; i < start_[(size_t) e + 1]; ++i) {
            tok_pin_[at] = pairs_[(size_t) i] / K;
            map_pin_[pairs_[(size_t) i]] = (int32_t) at;
            ++at;
        }
    const int64_t main_rows = at;
    if (!start_peer(il, T, x, peer_e, at, clamp, err)) return false;
    if (main_rows) {
        if (cudaMemcpyAsync(tok_, tok_pin_, (size_t) main_rows * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
            err = "glm5next prompt: the row tokens' upload failed";
            return false;
        }
        cudaEventRecord(host_done_, stream_);
        mmq::quantize(x, nullptr, xq_tok_, el.gu_type, g.n_embd, g.n_embd, T, stream_);
    }

    const bool zero_copy = mmq::read_past_bytes(el.gu_type, g.n_embd) == 0 &&
                           mmq::read_past_bytes(el.d_type, g.n_ff_exp) == 0;
    const size_t down_off = m_.expert_layout(il).down_off;
    int64_t pos = 0;
    for (size_t b0 = 0; b0 < main_e.size();) {
        // a launch: up to kPromptStageExperts experts, up to cap_ rows (one expert has at most T <= cap_)
        int nb = 0;
        int64_t rows = 0, max_rows = 0;
        while (b0 + (size_t) nb < main_e.size() && nb < kPromptStageExperts) {
            const int64_t c = n_rows(main_e[b0 + (size_t) nb]);
            if (nb > 0 && rows + c > cap_) break;
            rows += c;
            max_rows = std::max(max_rows, c);
            ++nb;
        }
        Stage& B = stage_[launch_++ % kPromptStages];
        cudaEventSynchronize(B.done);            // its blobs, pinned bounds, and pointer arrays are free
        bool staged = false;
        for (int q = 0; q < nb; ++q) {
            const int e = main_e[b0 + (size_t) q];
            if (zero_copy) {
                const core::ExpertTier::Source src = tier->locate(il, e);
                if (src.dev) {
                    B.w_gu_h[q] = src.dev;
                    B.w_d_h[q] = src.dev + down_off;
                    continue;
                }
            }
            uint8_t* dst = B.blobs + stride_ * (size_t) q;
            if (!copy_expert(il, e, dst, err)) return false;
            staged = true;
            if (zero_copy) {
                B.w_gu_h[q] = dst;
                B.w_d_h[q] = dst + down_off;
            }
        }
        if (staged) cudaEventRecord(B.copied, copy_);
        B.host[0] = 0;
        for (int q = 0; q < nb; ++q) B.host[q + 1] = B.host[q] + (int32_t) n_rows(main_e[b0 + (size_t) q]);
        cudaMemcpyAsync(B.bounds, B.host, (size_t) (nb + 1) * 4, cudaMemcpyHostToDevice, stream_);
        if (zero_copy) {
            cudaMemcpyAsync(B.w_gu, B.w_gu_h, (size_t) nb * sizeof(void*), cudaMemcpyHostToDevice, stream_);
            cudaMemcpyAsync(B.w_d, B.w_d_h, (size_t) nb * sizeof(void*), cudaMemcpyHostToDevice, stream_);
        }
        if (staged) cudaStreamWaitEvent(stream_, B.copied, 0);
        products(il, T, zero_copy ? nullptr : B.blobs, zero_copy ? B.w_gu : nullptr, zero_copy ? B.w_d : nullptr,
                 B.bounds, nb, pos, rows, max_rows, clamp);
        cudaEventRecord(B.done, stream_);
        b0 += (size_t) nb;
        pos += rows;
    }
    return finish(il, T, w, out, !peer_e.empty(), err);
}

bool PromptMoe::copy_expert(int il, int e, uint8_t* dst, std::string& err) {
    core::ExpertTier* tier = m_.tier();
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const core::ExpertTier::Source src = tier->locate(il, e);
    cudaError_t ce;
    if (src.dev) {
        ce = cudaMemcpyAsync(dst, src.dev, el.blob_bytes, cudaMemcpyDeviceToDevice, copy_);
    } else if (src.pinned) {
        ce = cudaMemcpyAsync(dst, src.pinned, el.blob_bytes, cudaMemcpyHostToDevice, copy_);
    } else if (const uint8_t* hb = tier->host_blob(il, e)) {
        ce = cudaMemcpyAsync(dst, hb, el.blob_bytes, cudaMemcpyHostToDevice, copy_);
    } else if (src.peer) {
        ce = cudaMemcpyPeerAsync(dst, m_.device(), src.peer, tier->peer_for(il)->device(), el.blob_bytes, copy_);
    } else {
        err = "glm5next prompt: expert " + std::to_string(e) + " of layer " + std::to_string(il) + " has no copy";
        return false;
    }
    if (ce != cudaSuccess) {
        err = std::string("glm5next prompt: staging an expert: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

void PromptMoe::products(int il, int T, const uint8_t* blobs, const void* const* w_gu, const void* const* w_d,
                         const int32_t* bounds, int nb, int64_t pos, int64_t rows, int64_t max_rows, float clamp) {
    const Geometry& g = m_.geo();
    const int E = g.n_embd, F = g.n_ff_exp;
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    mmq::gather_q8(xq_tok_, T, tok_ + pos, xq1_, rows, E, stream_);
    mmq::Product p;
    p.w = blobs;
    p.w_ptrs = w_gu;
    p.type = el.gu_type;
    p.w_rows = 2 * (int64_t) F;
    p.w_cols = E;
    p.expert_bytes = stride_;
    p.n = nb;
    p.xq = xq1_;
    p.bounds = bounds;
    p.ids = ident_;
    p.total_rows = rows;
    p.max_rows = max_rows;
    p.dst = gu_;
    p.ld_dst = p.w_rows;
    ctx_.run(p, stream_);
    if ((F % 4) == 0) {
        mmq::ClampedTails tails;
        const bool nvfp4 = el.gu_type == GGML_TYPE_NVFP4;
        if (nvfp4) {
            tails.ptrs = reinterpret_cast<const uint8_t* const*>(w_gu);
            tails.blobs = blobs;
            tails.stride = stride_;
            tails.tail_off = el.blob_bytes - kernels::cpu::kNvfp4Tail;
            tails.bounds = bounds;
            tails.n = nb;
        }
        mmq::swiglu_clamped_quantize(gu_, nullptr, xq2_, el.d_type, rows, F, clamp, stream_, nvfp4 ? &tails : nullptr,
                                     /*exact_exp=*/clamp <= 0.f);
    } else {
        if (clamp > 0.f)
            kernels::swiglu_clamped(gu_, gu_ + F, clamp, h_, rows, F, 2 * (int64_t) F, stream_);
        else
            kernels::swiglu_scaled(gu_, gu_ + F, nullptr, nullptr, h_, rows, F, 2 * (int64_t) F, stream_);
        mmq::quantize(h_, nullptr, xq2_, el.d_type, F, F, rows, stream_);
    }
    mmq::Product d;
    d.w = blobs ? blobs + m_.expert_layout(il).down_off : nullptr;
    d.w_ptrs = w_d;
    d.type = el.d_type;
    d.w_rows = E;
    d.w_cols = F;
    d.expert_bytes = stride_;
    d.n = nb;
    d.xq = xq2_;
    d.bounds = bounds;
    d.ids = ident_ + pos;
    d.total_rows = rows;
    d.max_rows = max_rows;
    d.dst = rows_;
    d.ld_dst = E;
    ctx_.run(d, stream_);
}

bool PromptMoe::finish(int il, int T, const float* w, float* out, bool peer, std::string& err) {
    const Geometry& g = m_.geo();
    if (peer && !m_.tier()->share_for(il)->join(stream_, err)) return false;
    if (cudaMemcpyAsync(map_, map_pin_, (size_t) T * g.n_used * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
        err = "glm5next prompt: the row map's upload failed";
        return false;
    }
    cudaEventRecord(host_done_, stream_);
    weighted_sum_map(rows_, map_, w, T, g.n_used, g.n_embd, out, stream_);
    if (const cudaError_t ce = cudaGetLastError(); ce != cudaSuccess) {
        err = std::string("glm5next prompt: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

// ---- the ring

uint64_t PromptMoe::ring_bytes() const {
    // a slot holds every expert of a layer but the second card's own (the RAM share it takes is decided per chunk)
    const Geometry& g = m_.geo();
    core::ExpertTier* tier = m_.tier();
    int most = 0;
    for (int l = 0; l < g.n_model_layers(); ++l) {
        if (!m_.has_experts(l)) continue;
        int n = 0;
        for (int e = 0; e < g.n_expert; ++e) n += !(tier->share_for(l) && tier->locate(l, e).peer);
        most = std::max(most, n);
    }
    uint64_t bytes=0;
    if (!stride_ || most < 0 || !math::mul(2ull*(uint64_t)most,stride_,bytes) || !math::add(bytes,read_past(m_.pack()),bytes)) return 0;
    return bytes;
}

bool PromptMoe::open_ring() {
    if (ring_) return true;
    const Geometry& g = m_.geo();
    const uint64_t bytes = ring_bytes();
    if (!bytes || !stride_ || g.n_expert <= 0) return false;
    const size_t past = read_past(m_.pack());
    if (bytes < past || (bytes-past)/2/stride_ > (uint64_t)g.n_expert || bytes > SIZE_MAX) return false;
    if (cudaMalloc((void**) &ring_, bytes) != cudaSuccess) {
        cudaGetLastError();
        ring_ = nullptr;
        return false;
    }
    ring_cap_ = (int) ((bytes - past) / 2 / stride_);
    const size_t bnd_bytes = 2 * ((size_t) g.n_expert + 1) * sizeof(int32_t);
    const size_t ptr_bytes = (size_t) g.n_expert * sizeof(void*);
    bool ok = cudaMemset(ring_ + bytes - past, 0, past) == cudaSuccess;
    for (int i = 0; i < 2 && ok; ++i)
        ok = cudaMalloc((void**) &rb_dev_[i], bnd_bytes) == cudaSuccess &&
             cudaHostAlloc((void**) &rb_pin_[i], bnd_bytes, cudaHostAllocDefault) == cudaSuccess &&
             cudaMalloc((void**) &rb_w_gu_dev_[i], ptr_bytes) == cudaSuccess &&
             cudaHostAlloc((void**) &rb_w_gu_pin_[i], ptr_bytes, cudaHostAllocDefault) == cudaSuccess &&
             cudaMalloc((void**) &rb_w_d_dev_[i], ptr_bytes) == cudaSuccess &&
             cudaHostAlloc((void**) &rb_w_d_pin_[i], ptr_bytes, cudaHostAllocDefault) == cudaSuccess &&
             cudaEventCreateWithFlags(&ring_copied_[i], cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&ring_done_[i], cudaEventDisableTiming) == cudaSuccess &&
             cudaEventRecord(ring_done_[i], stream_) == cudaSuccess;
    if (!ok) {
        cudaGetLastError();
        close_ring();
        return false;
    }
    ring_layer_[0] = ring_layer_[1] = -1;
    ring_has_copy_[0] = ring_has_copy_[1] = false;
    return true;
}

void PromptMoe::close_ring() {
    // the session's stream is gone by the time the pass is destroyed, so only a ring still open waits for it
    const bool any = ring_ || rb_dev_[0] || rb_dev_[1] || rb_pin_[0] || rb_pin_[1] ||
                     rb_w_gu_dev_[0] || rb_w_gu_dev_[1] || rb_w_gu_pin_[0] || rb_w_gu_pin_[1] ||
                     rb_w_d_dev_[0] || rb_w_d_dev_[1] || rb_w_d_pin_[0] || rb_w_d_pin_[1] ||
                     ring_copied_[0] || ring_copied_[1] || ring_done_[0] || ring_done_[1];
    if (!any) return;
    if (copy_) cudaStreamSynchronize(copy_);
    if (stream_) cudaStreamSynchronize(stream_);
    if (ring_) cudaFree(ring_);
    ring_ = nullptr;
    ring_cap_ = 0;
    for (int i = 0; i < 2; ++i) {
        if (rb_dev_[i]) cudaFree(rb_dev_[i]);
        if (rb_pin_[i]) cudaFreeHost(rb_pin_[i]);
        if (rb_w_gu_dev_[i]) cudaFree(rb_w_gu_dev_[i]);
        if (rb_w_gu_pin_[i]) cudaFreeHost(rb_w_gu_pin_[i]);
        if (rb_w_d_dev_[i]) cudaFree(rb_w_d_dev_[i]);
        if (rb_w_d_pin_[i]) cudaFreeHost(rb_w_d_pin_[i]);
        if (ring_copied_[i]) cudaEventDestroy(ring_copied_[i]);
        if (ring_done_[i]) cudaEventDestroy(ring_done_[i]);
        rb_dev_[i] = rb_pin_[i] = nullptr;
        rb_w_gu_dev_[i] = rb_w_gu_pin_[i] = rb_w_d_dev_[i] = rb_w_d_pin_[i] = nullptr;
        ring_copied_[i] = ring_done_[i] = nullptr;
        ring_layer_[i] = -1;
        ring_has_copy_[i] = false;
    }
}

void PromptMoe::plan_away(int il, int T, std::vector<uint8_t>& away) const {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert;
    core::ExpertTier* tier = m_.tier();
    away.assign((size_t) NE, 0);
    if (!tier->share_for(il)) return;
    const int64_t each = std::max<int64_t>(1, (int64_t) T * g.n_used / NE);
    std::vector<int> ram;
    int64_t main_rows = 0, peer_rows = 0;
    double main_bytes = 0;
    for (int e = NE - 1; e >= 0; --e) {
        const core::ExpertTier::Source src = tier->locate(il, e);
        if (src.peer) {
            away[(size_t) e] = 1;
            peer_rows += each;
        } else if (src.pinned) {
            ram.push_back(e);
        } else {
            main_rows += each;
            if (!src.dev) main_bytes += (double) m_.pack().experts[(size_t) il].blob_bytes;
        }
    }
    const int take = tier->peer_take(il, std::vector<int64_t>(ram.size(), each), main_rows, main_bytes, peer_rows, 0, 0.0);
    for (int i = 0; i < take; ++i) away[(size_t) ram[(size_t) i]] = 1;
}

void PromptMoe::ring_begin(int T) {
    if (!ring_) return;
    ring_layer_[0] = ring_layer_[1] = -1;
    ring_has_copy_[0] = ring_has_copy_[1] = false;
    for (int l = 0; l < m_.geo().n_model_layers(); ++l)
        if (m_.has_experts(l)) {
            ring_start(l, T);
            break;
        }
}

void PromptMoe::ring_start(int il, int T) {
    int slot_stock = il & 1;
#if defined(BLOOD_MF59_GLM5NEXT_PROMPT_MOE_HOST) && BLOOD_MF59_GLM5NEXT_PROMPT_MOE_HOST
    if (basalt::core::mf59::blood_mf59_enabled()) {
        auto slot = basalt::core::mf59::blood_ring_slot_validate((uint64_t) il);
        if (basalt::core::mf59::last_status() == basalt::core::mf59::Mf59Status::Ok) slot_stock = (int) slot;
    }
#endif
    const int slot = slot_stock;
    const Geometry& g = m_.geo();
    const int NE = g.n_expert;
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    core::ExpertTier* tier = m_.tier();
    const bool zero_copy = mmq::read_past_bytes(el.gu_type, g.n_embd) == 0 &&
                           mmq::read_past_bytes(el.d_type, g.n_ff_exp) == 0;
    plan_away(il, T, ring_away_[slot]);
    std::vector<int32_t>& pos = ring_pos_[slot];
    std::vector<const uint8_t*>& ptr = ring_ptr_[slot];
    pos.assign((size_t) NE, -1);
    ptr.assign((size_t) NE, nullptr);
    uint8_t* base = ring_ + (size_t) slot * (size_t) ring_cap_ * stride_;
    std::string err;
    int p = 0;
    bool waited = false;
    for (int e = 0; e < NE; ++e) {
        if (ring_away_[slot][(size_t) e]) continue;
        if (zero_copy) {
            const core::ExpertTier::Source src = tier->locate(il, e);
            if (src.dev) {
                ptr[(size_t) e] = src.dev;
                continue;
            }
        }
        if (p >= ring_cap_) continue;
        if (!waited) {
            cudaStreamWaitEvent(copy_, ring_done_[slot], 0);   // the layer that used the slot has multiplied
            waited = true;
        }
        uint8_t* dst = base + stride_ * (size_t) p;
        if (!copy_expert(il, e, dst, err)) break;
        pos[(size_t) e] = p++;
        ptr[(size_t) e] = dst;
    }
    ring_has_copy_[slot] = waited;
    if (waited) cudaEventRecord(ring_copied_[slot], copy_);
    ring_layer_[slot] = il;
}

bool PromptMoe::routed_ring(int il, int T, const float* x, const int32_t* ids, const float* w, float clamp, float* out,
                            std::string& err) {
    (void) ids;
    const Geometry& g = m_.geo();
    const int K = g.n_used, NE = g.n_expert;
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const bool zero_copy = mmq::read_past_bytes(el.gu_type, g.n_embd) == 0 &&
                           mmq::read_past_bytes(el.d_type, g.n_ff_exp) == 0;
    const int slot = il & 1;
    if (ring_layer_[slot] != il) ring_start(il, T);
    auto n_rows = [&](int e) { return (int64_t) (start_[(size_t) e + 1] - start_[(size_t) e]); };
    const std::vector<int32_t>& pos = ring_pos_[slot];
    const std::vector<const uint8_t*>& ptr = ring_ptr_[slot];
    // Bounded host plan covers the entire row map, ordered peer experts, launch bounds and
    // launch descriptors. The stock copy/event/peer/device path owns all pointers and resources.
    namespace gr = basalt::core::glm_ring;
    gr::Words plan;
    gr::Layout pl{};
    bool use_plan=false;
    if (gr::enabled() && NE>0 && (uint64_t)NE<=gr::max_ne) {
        if (start_.size()!=(size_t)NE+1 || pos.size()!=(size_t)NE || ptr.size()!=(size_t)NE ||
            start_.back()<0 || (size_t)start_.back()>pairs_.size() || ring_cap_<0) {
            err="glm5next prompt: invalid ring route state"; return false;
        }
        gr::Words in{1,(uint64_t)NE,(uint64_t)T,(uint64_t)K,(uint64_t)cap_,(uint64_t)zero_copy,
                     (uint64_t)(m_.tier()->share_for(il)!=nullptr),(uint64_t)ring_cap_};
        for (auto q:start_) in.push_back((uint64_t)q);
        for (auto q:pos) in.push_back(q==-1?gr::missing:(uint64_t)q);
        for (auto q:ptr) in.push_back(q?1:0);
        for (int j=0;j<start_.back();++j) in.push_back((uint64_t)pairs_[(size_t)j]);
        gr::Words expected;
        if (!gr::layout(in,pl) || !gr::stock(in,expected)) {
            err="glm5next prompt: invalid ring route plan"; return false;
        }
        use_plan=gr::blood(in,expected,plan);
    }
    // the main card's rows in expert/slot order, the second card's after them; an expert in neither (a slot too small
    // for the layer) goes to the staged path's buffers through the second card's share or, without one, is refused
    std::vector<int> peer_e, active;
    int64_t at = 0;
    int n_slot = 0;
    if (use_plan) {
        gr::note_consumed();
        at=(int64_t)plan[2]; n_slot=(int)plan[7];
        // Publish only the main owner's rows now. Native start_peer owns its
        // incremental row writes; a missing source must leave later rows at -1.
        for (uint64_t j=0;j<pl.p;++j)
            map_pin_[j]=plan[pl.map+j]<plan[2]?(int32_t)plan[pl.map+j]:-1;
        for (int64_t j=0;j<at;++j) tok_pin_[j]=(int32_t)plan[pl.tok+j];
        for (uint64_t j=0;j<plan[3];++j) peer_e.push_back((int)plan[pl.peer+j]);
        for (uint64_t j=0;j<plan[4];++j) active.push_back((int)plan[pl.active+j]);
    } else
    for (int e = 0; e < NE; ++e) {
        if (ptr[(size_t) e] != nullptr) {
            if (pos[(size_t) e] >= 0) n_slot = std::max(n_slot, pos[(size_t) e] + 1);
            if (n_rows(e)) {
                if (zero_copy) active.push_back(e);
                for (int32_t i = start_[(size_t) e]; i < start_[(size_t) e + 1]; ++i) {
                    tok_pin_[at] = pairs_[(size_t) i] / K;
                    map_pin_[pairs_[(size_t) i]] = (int32_t) at;
                    ++at;
                }
            }
        } else if (n_rows(e)) {
            if (!m_.tier()->share_for(il)) {
                err = "glm5next prompt: expert " + std::to_string(e) + " of layer " + std::to_string(il) +
                      " is in no ring place";
                return false;
            }
            peer_e.push_back(e);
        }
    }
    const int64_t main_rows = at;
    if (!start_peer(il, T, x, peer_e, at, clamp, err)) return false;
    if (main_rows) {
        if (cudaMemcpyAsync(tok_, tok_pin_, (size_t) main_rows * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
            err = "glm5next prompt: the row tokens' upload failed";
            return false;
        }
        cudaEventRecord(host_done_, stream_);
        mmq::quantize(x, nullptr, xq_tok_, el.gu_type, g.n_embd, g.n_embd, T, stream_);
    }
    cudaEventSynchronize(ring_done_[slot]);   // rb_pin_[slot] and rb_w_*_pin_[slot] from il - 2 are free
    if (use_plan) {
        for (uint64_t j=0;j<plan[6];++j) rb_pin_[slot][j]=(int32_t)plan[pl.bounds+j];
        if (zero_copy) {
            const size_t down_off=m_.expert_layout(il).down_off;
            for (uint64_t j=0;j<plan[4];++j) {
                const int e=(int)plan[pl.active+j];
                rb_w_gu_pin_[slot][j]=ptr[(size_t)e];
                rb_w_d_pin_[slot][j]=ptr[(size_t)e]+down_off;
            }
            if (plan[6]) {
                cudaMemcpyAsync(rb_dev_[slot],rb_pin_[slot],(size_t)plan[6]*sizeof(int32_t),cudaMemcpyHostToDevice,stream_);
                cudaMemcpyAsync(rb_w_gu_dev_[slot],rb_w_gu_pin_[slot],(size_t)plan[4]*sizeof(void*),cudaMemcpyHostToDevice,stream_);
                cudaMemcpyAsync(rb_w_d_dev_[slot],rb_w_d_pin_[slot],(size_t)plan[4]*sizeof(void*),cudaMemcpyHostToDevice,stream_);
            }
        } else if (plan[6]) cudaMemcpyAsync(rb_dev_[slot],rb_pin_[slot],(size_t)plan[6]*sizeof(int32_t),cudaMemcpyHostToDevice,stream_);
        if (ring_has_copy_[slot]) cudaStreamWaitEvent(stream_,ring_copied_[slot],0);
        const uint8_t* base=ring_+(size_t)slot*(size_t)ring_cap_*stride_;
        for (uint64_t j=0;j<plan[5];++j) {
            const uint64_t q=pl.launch+6*j;const auto first=plan[q];const auto n=(int)plan[q+1];
            const auto r0=(int64_t)plan[q+2],rows=(int64_t)plan[q+3],mx=(int64_t)plan[q+4];const auto b=plan[q+5];
            if(zero_copy) products(il,T,nullptr,rb_w_gu_dev_[slot]+first,rb_w_d_dev_[slot]+first,rb_dev_[slot]+b,n,r0,rows,mx,clamp);
            else products(il,T,base+stride_*(size_t)first,nullptr,nullptr,rb_dev_[slot]+b,n,r0,rows,mx,clamp);
        }
    } else
    if (zero_copy) {
        const size_t down_off = m_.expert_layout(il).down_off;
        struct L { int w0, n; int64_t r0, rows, max_rows; int b; };
        std::vector<L> launches;
        int nbnd = 0, nw = 0;
        int64_t r = 0;
        for (size_t i = 0; i < active.size();) {
            L l{nw, 0, r, 0, 0, nbnd};
            rb_pin_[slot][nbnd++] = 0;
            while (i < active.size() && l.n < kPromptRingLaunch) {
                const int e = active[i];
                const int64_t c = n_rows(e);
                if (l.n > 0 && l.rows + c > cap_) break;
                l.rows += c;
                l.max_rows = std::max(l.max_rows, c);
                rb_pin_[slot][nbnd++] = (int32_t) l.rows;
                rb_w_gu_pin_[slot][nw] = ptr[(size_t) e];
                rb_w_d_pin_[slot][nw] = ptr[(size_t) e] + down_off;
                ++nw;
                ++l.n;
                ++i;
            }
            r += l.rows;
            launches.push_back(l);
        }
        if (nbnd > 0) {
            cudaMemcpyAsync(rb_dev_[slot], rb_pin_[slot], (size_t) nbnd * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
            cudaMemcpyAsync(rb_w_gu_dev_[slot], rb_w_gu_pin_[slot], (size_t) nw * sizeof(void*), cudaMemcpyHostToDevice,
                            stream_);
            cudaMemcpyAsync(rb_w_d_dev_[slot], rb_w_d_pin_[slot], (size_t) nw * sizeof(void*), cudaMemcpyHostToDevice,
                            stream_);
        }
        if (ring_has_copy_[slot]) cudaStreamWaitEvent(stream_, ring_copied_[slot], 0);
        for (const L& l : launches)
            products(il, T, nullptr, rb_w_gu_dev_[slot] + l.w0, rb_w_d_dev_[slot] + l.w0, rb_dev_[slot] + l.b, l.n, l.r0,
                     l.rows, l.max_rows, clamp);
    } else {
        // the launches: runs of consecutive slot places, an expert with no rows taking an empty bound
        std::vector<int> by_place((size_t) n_slot, -1);
        for (int e = 0; e < NE; ++e)
            if (pos[(size_t) e] >= 0) by_place[(size_t) pos[(size_t) e]] = e;
        struct L { int p0, n; int64_t r0, rows, max_rows; int b; };
        std::vector<L> launches;
        int nbnd = 0;
        int64_t r = 0;
        for (int p = 0; p < n_slot;) {
            L l{p, 0, r, 0, 0, nbnd};
            rb_pin_[slot][nbnd++] = 0;
            while (p < n_slot && l.n < kPromptRingLaunch) {
                const int64_t c = by_place[(size_t) p] >= 0 ? n_rows(by_place[(size_t) p]) : 0;
                if (l.n > 0 && l.rows + c > cap_) break;
                l.rows += c;
                l.max_rows = std::max(l.max_rows, c);
                rb_pin_[slot][nbnd++] = (int32_t) l.rows;
                ++l.n;
                ++p;
            }
            r += l.rows;
            if (l.rows) launches.push_back(l);
        }
        if (nbnd > 0)
            cudaMemcpyAsync(rb_dev_[slot], rb_pin_[slot], (size_t) nbnd * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        if (ring_has_copy_[slot]) cudaStreamWaitEvent(stream_, ring_copied_[slot], 0);
        const uint8_t* base = ring_ + (size_t) slot * (size_t) ring_cap_ * stride_;
        for (const L& l : launches)
            products(il, T, base + stride_ * (size_t) l.p0, nullptr, nullptr, rb_dev_[slot] + l.b, l.n, l.r0, l.rows,
                     l.max_rows, clamp);
    }
    cudaEventRecord(ring_done_[slot], stream_);
    // The next routed layer's copies go out once this layer's products are queued, so the card has work while this
    // thread issues them: they run behind this layer's copies, while it multiplies and the next attention reads.
    for (int l = il + 1; l < g.n_model_layers(); ++l)
        if (m_.has_experts(l)) {
            if (ring_layer_[l & 1] != l) ring_start(l, T);
            break;
        }
    return finish(il, T, w, out, !peer_e.empty(), err);
}

}  // namespace basalt::models::glm5next
