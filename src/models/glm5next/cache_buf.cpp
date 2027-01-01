// src/models/glm5next/cache_buf.cpp - allocating and addressing the three caches.
#include "models/glm5next/cache_buf.hpp"

#include "basalt/core/mf20_glm5next_cache_decision.hpp"
#include "basalt/log.hpp"

#include <cstdlib>

namespace basalt::models::glm5next {

namespace {
bool alloc_f32(float** out, size_t floats, const char* what, std::string& err) {
    const cudaError_t e = cudaMalloc(reinterpret_cast<void**>(out), floats * sizeof(float));
    if (e != cudaSuccess) {
        err = std::string("out of device memory for the ") + what + " cache";
        return false;
    }
    return true;
}
}  // namespace

GlmCaches::~GlmCaches() { free(); }

bool GlmCaches::alloc(const CacheDims& d, uint64_t context, int n_seq, std::string& err) {
    free();
    // MF20: the cache alloc validate in pure Blood under BLOOD_MF20_GLM5NEXT_CACHE_DECISION (mode 5): n_seq <= 0 ||
    // context == 0 || (d.n_kda == 0 && d.n_mla == 0) -> "glm5next: cache alloc with an empty geometry".
#ifdef BLOOD_MF20_GLM5NEXT_CACHE_DECISION
    if (basalt::core::mf20::blood_mf20_enabled()) {
        auto v = basalt::core::mf20::blood_cache_alloc_validate((int64_t) n_seq, (int64_t) context,
                (uint64_t) d.n_kda, (uint64_t) d.n_mla);
        if (basalt::core::mf20::last_status() == basalt::core::mf20::Mf20Status::Ok && !v.ok) {
            err = "glm5next: cache alloc with an empty geometry";
            return false;
        }
    }
#endif
    if (n_seq <= 0 || context == 0 || (d.n_kda == 0 && d.n_mla == 0)) {
        err = "glm5next: cache alloc with an empty geometry";
        return false;
    }
    dims_ = d;
    context_ = context;
    n_seq_ = n_seq;

    // MF20: the cache alloc strides in pure Blood under BLOOD_MF20_GLM5NEXT_CACHE_DECISION (mode 3): state_stride /
    // conv_stride / mla_stride / pooled_stride / pend_stride.
    // M322: consume the Blood strides on a clean result (the genuine consumer return); the stock recompute is the
    // typed fallback (it used to overwrite the Blood strides unconditionally).
    bool strides_ok = false;
#ifdef BLOOD_MF20_GLM5NEXT_CACHE_DECISION
    if (basalt::core::mf20::blood_mf20_enabled()) {
        auto v = basalt::core::mf20::blood_cache_alloc_strides((uint64_t) d.n_head, (uint64_t) d.head_dim,
                (uint64_t) d.conv, (uint64_t) context, (uint64_t) d.kv_lora, (uint64_t) d.n_pools(context),
                (uint64_t) d.idx_dim, (uint64_t) d.kpool, (uint64_t) kIndexerPendingRows);
        if (basalt::core::mf20::last_status() == basalt::core::mf20::Mf20Status::Ok) {
            state_stride_ = v.state_stride;
            conv_stride_ = v.conv_stride;
            mla_stride_ = v.mla_stride;
            pooled_stride_ = v.pooled_stride;
            pend_stride_ = v.pend_stride;
            strides_ok = true;
        }
    }
#endif
    if (!strides_ok) {
        state_stride_ = (size_t) d.n_head * d.head_dim * d.head_dim;
        conv_stride_ = 3ull * (d.conv > 0 ? d.conv - 1 : 0) * d.n_head * d.head_dim;
        mla_stride_ = (size_t) context * d.kv_lora;
        // one pool slot at least, so the accessor is never a null pointer on a context shorter than a pool
        const size_t pools = d.n_pools(context) ? (size_t) d.n_pools(context) : 1;
        pooled_stride_ = pools * d.idx_dim;
        pend_stride_ = (size_t) kIndexerPendingRows * (d.kpool > 1 ? d.kpool - 1 : 0) * d.idx_dim;
    }

    const size_t n = (size_t) n_seq;
    dlat_stride_ = mla_stride_;   // same rows, its own block
    size_t f_state, f_conv, f_latent, f_dlat, f_pooled, f_pend;
    // MF20: the cache alloc bytes in pure Blood under BLOOD_MF20_GLM5NEXT_CACHE_DECISION (mode 4): f_state / f_conv /
    // f_latent / f_dlat / f_pooled / f_pend / bytes; the stock keeps the alloc_f32.
    // M322: consume the Blood cache alloc bytes + f_* on a clean result (the genuine consumer return); the stock
    // f_* recompute + bytes_ sum are the typed fallback (the Blood f_* / bytes used to be discarded).
    bool bytes_ok = false;
#ifdef BLOOD_MF20_GLM5NEXT_CACHE_DECISION
    if (basalt::core::mf20::blood_mf20_enabled()) {
        auto v = basalt::core::mf20::blood_cache_alloc_bytes((uint64_t) n_seq, (uint64_t) d.n_kda,
                (uint64_t) d.n_mla, (uint64_t) d.n_mla_draft, (uint64_t) d.n_idx, state_stride_, conv_stride_,
                mla_stride_, dlat_stride_, pooled_stride_, pend_stride_);
        if (basalt::core::mf20::last_status() == basalt::core::mf20::Mf20Status::Ok) {
            f_state = v.f_state; f_conv = v.f_conv; f_latent = v.f_latent; f_dlat = v.f_dlat;
            f_pooled = v.f_pooled; f_pend = v.f_pend;
            bytes_ = v.bytes;
            bytes_ok = true;
        }
    }
#endif
    if (!bytes_ok) {
        f_state = n * d.n_kda * state_stride_;
        f_conv = n * d.n_kda * conv_stride_;
        f_latent = n * d.n_mla * mla_stride_;
        f_dlat = n * (size_t) d.n_mla_draft * dlat_stride_;
        f_pooled = n * d.n_idx * pooled_stride_;
        f_pend = n * d.n_idx * pend_stride_;
    }
    if (!alloc_f32(&state_, f_state, "KDA state", err)) goto fail;
    if (!alloc_f32(&conv_, f_conv, "KDA conv", err)) goto fail;
    if (!alloc_f32(&latent_, f_latent, "MLA latent", err)) goto fail;
    if (f_dlat && !alloc_f32(&dlat_, f_dlat, "drafter latent", err)) goto fail;
    if (!alloc_f32(&pooled_, f_pooled, "indexer pooled keys", err)) goto fail;
    if (f_pend && !alloc_f32(&pend_, f_pend, "indexer pending rows", err)) goto fail;

    if (!bytes_ok) bytes_ = (uint64_t)(f_state + f_conv + f_latent + f_dlat + f_pooled + f_pend) * sizeof(float);

    // a fresh sequence: the recurrent state and conv history start empty
    cudaMemset(state_, 0, f_state * sizeof(float));
    if (conv_stride_) cudaMemset(conv_, 0, f_conv * sizeof(float));
    // The first drafter latent has no predecessor hidden and remains the empty causal origin.
    for (int seq = 0; seq < n_seq; ++seq)
        for (int layer = 0; layer < d.n_mla_draft; ++layer)
            if (cudaMemset(draft_latent(seq, layer), 0, (size_t) d.kv_lora * sizeof(float)) != cudaSuccess) {
                err = "glm5next: the empty drafter latent could not be initialized";
                goto fail;
            }
    return true;

fail:
    free();
    return false;
}

void GlmCaches::free() {
    cudaFree(state_);
    cudaFree(conv_);
    cudaFree(latent_);
    cudaFree(dlat_);
    cudaFree(pooled_);
    cudaFree(pend_);
    state_ = conv_ = latent_ = dlat_ = pooled_ = pend_ = nullptr;
    context_ = 0;
    n_seq_ = 0;
    bytes_ = 0;
}

void GlmCaches::reset(int seq, cudaStream_t stream) {
    if (!state_ || seq < 0 || seq >= n_seq_) return;
    const size_t f_state = (size_t) dims_.n_kda * state_stride_;    // one sequence's state, all its KDA layers
    const size_t f_conv = (size_t) dims_.n_kda * conv_stride_;
    if (cudaMemsetAsync(state_ + (size_t) seq * f_state, 0, f_state * sizeof(float), stream) != cudaSuccess ||
        (f_conv && cudaMemsetAsync(conv_ + (size_t) seq * f_conv, 0, f_conv * sizeof(float), stream) != cudaSuccess)) {
        basalt::log::warn("basalt glm5next caches", "reset of sequence %d did not run: %s", seq,
                          cudaGetErrorString(cudaGetLastError()));
    }
}

float* GlmCaches::kda_state(int seq, int kda_layer) const {
    return state_ + ((size_t) seq * dims_.n_kda + kda_layer) * state_stride_;
}
float* GlmCaches::kda_conv(int seq, int kda_layer) const {
    return conv_ + ((size_t) seq * dims_.n_kda + kda_layer) * conv_stride_;
}
float* GlmCaches::mla_latent(int seq, int mla_layer) const {
    return latent_ + ((size_t) seq * dims_.n_mla + mla_layer) * mla_stride_;
}
float* GlmCaches::draft_latent(int seq, int draft_mla_layer) const {
    return dlat_ + ((size_t) seq * (size_t) dims_.n_mla_draft + draft_mla_layer) * dlat_stride_;
}
float* GlmCaches::idx_pooled(int seq, int idx_layer) const {
    return pooled_ + ((size_t) seq * dims_.n_idx + idx_layer) * pooled_stride_;
}
float* GlmCaches::idx_pending(int seq, int idx_layer) const {
    return pend_ + ((size_t) seq * dims_.n_idx + idx_layer) * pend_stride_;
}

std::vector<std::pair<float*, size_t>> GlmCaches::running_blocks(int seq) const {
    std::vector<std::pair<float*, size_t>> out;
    if (!state_ || seq < 0 || seq >= n_seq_) return out;
    const size_t n_kda = (size_t) dims_.n_kda, n_idx = (size_t) dims_.n_idx;
    if (n_kda) out.push_back({state_ + (size_t) seq * n_kda * state_stride_, n_kda * state_stride_});
    if (n_kda && conv_stride_) out.push_back({conv_ + (size_t) seq * n_kda * conv_stride_, n_kda * conv_stride_});
    if (n_idx && pend_stride_) out.push_back({pend_ + (size_t) seq * n_idx * pend_stride_, n_idx * pend_stride_});
    return out;
}

}  // namespace basalt::models::glm5next
