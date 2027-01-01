#include "run.hpp"
#include "basalt/core/m272_blood_prefill_ahead_handoff.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/core/peer_experts.hpp"
#include <algorithm>
#include <utility>
#include <vector>

namespace basalt::prefill {
using namespace detail;

// A chunk below stream_all_min(): each layer's MoE half also runs the next layer's router on its FFN rows, and the
// experts that guess gives more rows than the CPU share takes (most first; not resident, not the peer's) are
// copied ahead into the ring's slots past STAGE for that layer's parity, once this layer has every input of its
// combine (the CPU's and the peer's rows cross the same link): the link then works through this layer's end and
// the next one's attention half, when it would idle.  The next layer reads the ones its routing picked in place;
// what was copied ahead never changes what is computed or in which order.
bool Prefill::Run::Chunk::copy_ahead(int64_t L) {
#ifdef BLOOD_M272_PREFILL_AHEAD_HANDOFF
    if (basalt::core::m272::blood_prefill_ahead_handoff_enabled()) {
        // the guards FIRST (stock order, short-circuit): skip_last_layer_tail(L) is the last term, so the
        // stock only calls it when the other guards pass. Reading host_res[L*ne+e] / m.src->pinned / the QSA
        // state before these guards would be out of bounds (L >= c_le) or a null deref (m.src).
        if (ahead_n <= 0 || L >= c_le || m.guess_layer != L || skip_last_layer_tail(L)) return true;
        // the QSA K/V-stream skip (a layer whose K/V streams from the host uploads on the compute stream).
        bool qsa_kv_stream = false;
        if (core::is_qsa_layer(g, L)) {
            int64_t qi = 0;
            for (int64_t i = 0; i < L; ++i) qi += core::is_qsa_layer(g, i) ? 1 : 0;
            qsa_kv_stream = ss.qsa_states[(size_t) qi].kv_mode == 1;
        }
        if (qsa_kv_stream) return true;
        // now the per-expert arrays (the guards passed: L is in range, m.src is valid): the router's guessed
        // rows, residency, the peer / ring-peer exclusivity, the pinned source. C keeps the CUDA event + the
        // stage DMA + the blob-null skip.
        const int64_t ne = m.g->n_expert;
        std::vector<int64_t> guess_rows((size_t) ne), host_res((size_t) ne);
        std::vector<uint64_t> peer_has((size_t) ne), ring_peer((size_t) ne), pinned((size_t) ne);
        for (int32_t e = 0; e < (int32_t) ne; ++e) {
            guess_rows[(size_t) e] = m.guess_rows[(size_t) e];
            host_res[(size_t) e] = m.host_res[(size_t) L * ne + e];
            peer_has[(size_t) e] = (ppc && ppc->peer && ppc->peer->has(L, e)) ? 1u : 0u;
            ring_peer[(size_t) e] = (m.ring_peer && m.ring_peer->exclusive() && m.ring_peer->has(L, e)) ? 1u : 0u;
            pinned[(size_t) e] = m.src->pinned(L, e) ? 1u : 0u;
        }
        const auto plan = basalt::core::m272::blood_copy_ahead_plan(
            ahead_n, L, c_le, m.guess_layer, skip_last_layer_tail(L), qsa_kv_stream, (uint64_t) ne,
            (uint64_t) basalt::kernels::cpu::MAXT, (uint64_t) STAGE, guess_rows.data(), host_res.data(),
            peer_has.data(), ring_peer.data(), pinned.data());
        // the guards + QSA passed, so Blood's skip is 0; the want list is what C runs.
        if (plan.skip) return true;
        if (m.ahead_ev == nullptr && cudaEventCreateWithFlags(&m.ahead_ev, cudaEventDisableTiming) != cudaSuccess) {
            m.ahead_ev = nullptr;
            return true;
        }
        const int b = (int) plan.b;
        std::vector<int32_t>& slot_of = m.ahead_slot[b];
        std::fill(slot_of.begin(), slot_of.end(), -1);
        m.ahead_layer[b] = L;
        if (cudaEventRecord(m.ahead_ev, m.cs) != cudaSuccess || cudaStreamWaitEvent(m.copy, m.ahead_ev, 0) != cudaSuccess) {
            err = "prefill: cannot order expert copies ahead";
            return false;
        }
        // Blood planned the want list (sorted most-rows-first) + the parity + the slot base; C assigns the
        // slot per non-null blob (the stock's k++ skips a null blob) and runs the stage DMA.
        int k = 0;
        for (uint64_t i = 0; i < plan.n_cand && k < ahead_n; ++i) {
            const int32_t e = (int32_t) plan.want_expert[i];
            const uint8_t* bl = m.src->blob(L, e);
            if (bl == nullptr) continue;
            const int sl = (int) plan.slot_base + k++;
            if (!stage(sl, {(int32_t) L, e, bl, -1, nullptr}, (size_t) lay0.blob_size(L, e), false, err)) return false;
            slot_of[(size_t) e] = sl;
            ++owner.stats_.experts_streamed;
            ++owner.stats_.experts_dma;
        }
        return true;
    }
#endif
    if (ahead_n <= 0 || L >= c_le || m.guess_layer != L || skip_last_layer_tail(L)) return true;
    // a layer whose K/V streams from the host uploads it on the compute stream: no copies ahead of it
    if (core::is_qsa_layer(g, L)) {
        int64_t qi = 0;
        for (int64_t i = 0; i < L; ++i) qi += core::is_qsa_layer(g, i) ? 1 : 0;
        if (ss.qsa_states[(size_t) qi].kv_mode == 1) return true;
    }
    if (m.ahead_ev == nullptr && cudaEventCreateWithFlags(&m.ahead_ev, cudaEventDisableTiming) != cudaSuccess) {
        m.ahead_ev = nullptr;
        return true;
    }
    std::vector<std::pair<int32_t, int32_t>> want;   // (-rows, expert)
    for (int32_t e = 0; e < (int32_t) m.g->n_expert; ++e) {
        const int32_t c = m.guess_rows[(size_t) e];
        if (c <= basalt::kernels::cpu::MAXT || m.host_res[(size_t) L * m.g->n_expert + e] >= 0) continue;
        if (ppc && ppc->peer && ppc->peer->has(L, e)) continue;
        if (m.ring_peer && m.ring_peer->exclusive() && m.ring_peer->has(L, e)) continue;
        if (!m.src->pinned(L, e)) continue;
        want.emplace_back(-c, e);
    }
    std::sort(want.begin(), want.end());
    const int b = (int) (L & 1);
    std::vector<int32_t>& slot_of = m.ahead_slot[b];
    std::fill(slot_of.begin(), slot_of.end(), -1);
    m.ahead_layer[b] = L;
    if (cudaEventRecord(m.ahead_ev, m.cs) != cudaSuccess || cudaStreamWaitEvent(m.copy, m.ahead_ev, 0) != cudaSuccess) {
        err = "prefill: cannot order expert copies ahead";
        return false;
    }
    int k = 0;
    for (size_t i = 0; i < want.size() && k < ahead_n; ++i) {
        const int32_t e = want[i].second;
        const uint8_t* bl = m.src->blob(L, e);
        if (bl == nullptr) continue;
        const int sl = STAGE + b * ahead_n + k++;
        if (!stage(sl, {(int32_t) L, e, bl, -1, nullptr}, (size_t) lay0.blob_size(L, e), false, err)) return false;
        slot_of[(size_t) e] = sl;
        ++owner.stats_.experts_streamed;
        ++owner.stats_.experts_dma;
    }
    return true;
}

}  // namespace basalt::prefill
