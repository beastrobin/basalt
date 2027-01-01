// Exact pre-graft single/TP2 owner functions from baseline; only method names differ.
// Test reference, never linked into the runtime.
bool Session::ensure_stock(int64_t positions, bool& refused, std::string& err, bool* host_pressure) {
    if (m_.tp2()) return ensure_tp2(positions, refused, err);
    refused = false;
    if (host_pressure) *host_pressure = false;
    if (positions <= backed_) return true;
    if (positions > m_.context()) {
        err = "position " + std::to_string(positions - 1) + " is past the context of " + std::to_string(m_.context());
        return false;
    }
    struct IdleGuard {
        Session& s;
        bool armed = false;
        ~IdleGuard() {
            if (armed && s.backed_ == 0 && s.pk_.backed() > 0) s.pk_.trim(0, s.m_.kv_pool());
        }
    } idle_guard{*this, m_.claim_idle_kv(this)};
    if (m_.kv_host_vmm()) {
        const auto host_fits = [&] {
            const uint64_t need = pk_.host_growth(positions);
            if (need == 0) return true;
            bool known = false;
            const uint64_t avail = platform::ram_budget(&known, true);
            return !known || need <= avail;
        };
        if (!host_fits()) {
            m_.reclaim_idle_kv(this, UINT64_MAX, 0, 0, false);
            if (!host_fits()) {
                refused = true;
                if (host_pressure) *host_pressure = true;
                err = "--kv-resident host: not enough pinned RAM to back " + std::to_string(positions) + " positions";
                return false;
            }
        }
    }
    core::SharedKvPool& pool = m_.kv_pool();
    const auto pool_short_for = [&] {
        const std::lock_guard<std::mutex> lk(pool.mu);
        return pk_.growth(positions) > pool.pool.free();
    };
    if (pool_short_for()) {
        m_.reclaim_idle_kv(this, pk_.growth(positions), 0, 0, false);
        const std::lock_guard<std::mutex> lk(pool.mu);
        const uint64_t need = pk_.growth(positions);
        if (need > pool.pool.free()) {
            refused = true;
            err = "the KV pool has no room for " + std::to_string(positions) + " positions in this slot (" +
                  std::to_string(pool.pool.free() >> 20) + " MiB free, " + std::to_string(need >> 20) + " MiB needed)";
            return false;
        }
    }
    // the card short of room: the tier's grown slots close, then copies-only tiers lend part or all of their copies;
    // when expert homes keep nothing lendable, KV growth eats into the soft prompt reserve down to free_floor() rather
    // than refusing the conversation (what the cells leave, the tier takes back via restore_tier).
    core::ExpertTier* const tier = m_.tier();
    const bool has_homes = tier->main_card_homes() > 0;
    KvEnsureState st;
    for (;;) {
        bool short_pool = false;
        std::string e;
        const uint64_t prompt_room = m_.prompt_room();   // read again each attempt: ending the prompt frees its buffers
        const uint64_t shrinkable_ext = kv_ensure_shrinkable_ext(tier->frozen(), !has_homes && tier->partial_lend(), tier->mapped_ext());
        const uint64_t keep_free =
            kv_ensure_keep_free(tier->free_floor(), prompt_room, st, m_.experts()->copy_bytes(), shrinkable_ext);
        if (pk_.back(positions, pool, stream_, short_pool, e, keep_free)) break;
        bool pool_short = false;
        {
            const std::lock_guard<std::mutex> lk(pool.mu);
            pool_short = pk_.growth(positions) > pool.pool.free();
        }
        if (pool_short || !pk_.usable()) {   // the pool is short (refused), or a map failed for another reason than room
            if (st.needs_restore() && !prompt_->restore_tier(stream_, err)) return false;
            refused = pool_short;
            err = "the caches cannot grow to " + std::to_string(positions) + " positions: " + e;
            return false;
        }
        // Host RAM exhaustion cannot be relieved by shrinking/lending VRAM experts or swapping slots to RAM.
        if (m_.kv_host_vmm() && pk_.host_out_of_memory()) {
            if (m_.reclaim_idle_kv(this, UINT64_MAX, 0, 0, false)) continue;
            if (st.needs_restore() && !prompt_->restore_tier(stream_, err)) return false;
            refused = true;
            if (host_pressure) *host_pressure = true;
            err = "the caches cannot grow to " + std::to_string(positions) + " positions (host RAM full): " + e;
            return false;
        }
        // Reclaim empty idle-kept slot state first, then return optional decode copies before disturbing the tier.
        if (m_.reclaim_idle_kv(this, 0, pk_.growth(positions), keep_free, true)) continue;
        if (m_.experts()->copy_bytes()) {
            if (!m_.experts()->release_copies(stream_, err)) return false;
            continue;
        }
        // When elastic ext_ holds part of the prompt reserve, try dropping only the leftover soft prompt slack before
        // shrinking and reloading the whole ext_ arena (still shrinking if free_floor itself is short).
        if (has_homes && shrinkable_ext > 0 && st.keep_prompt && prompt_room > shrinkable_ext) {
            st.keep_prompt = false;
            continue;
        }
        const KvEnsureStep step = kv_ensure_next_step(st, tier->frozen(), has_homes, tier->partial_lend(), prompt_room);
        if (step == KvEnsureStep::DropPromptRoom) {
            st.keep_prompt = false;
            continue;
        }
        if (step == KvEnsureStep::Refuse) {
            if (st.needs_restore() && !prompt_->restore_tier(stream_, err)) return false;
            refused = true;
            size_t fr = 0, tot = 0;
            if (core::gpu_mem_info(&fr, &tot) != cudaSuccess) (void) cudaGetLastError();
            err = "the caches cannot grow to " + std::to_string(positions) + " positions (" + std::to_string(pk_.growth(positions) >> 20) +
                  " MiB, " + std::to_string(fr >> 20) + " MiB free): " + e +
                  "; a smaller --max-context leaves more for the expert tier";
            return false;
        }
        if (!prompt_end(err) || cudaStreamSynchronize(stream_) != cudaSuccess) return false;
        if (step == KvEnsureStep::Shrink) {
            tier->shrink();
            st.shrunk = true;
            st.attempt = 1;
        } else if (step == KvEnsureStep::PartialLend && tier->lend(pk_.growth(positions) + (st.keep_prompt ? prompt_room : 0))) {
            st.lent = true;
            st.attempt = 2;
        } else {
            std::string r;
            if (st.lent && !tier->reclaim(r)) basalt::log::warn("basalt mistral5", "the expert tier: %s", r.c_str());
            tier->lend_all();
            st.lent = true;
            st.attempt = 3;
        }
        tier->settle();   // the slots given up are unmapped once their experts' copies landed
        if (!m_.experts()->prompt_begin(stream_, err) || cudaStreamSynchronize(stream_) != cudaSuccess) return false;
    }
    backed_ = positions;
    idle_guard.armed = false;
    return !st.needs_restore() || prompt_->restore_tier(stream_, err);
}

void Session::kv_trim_stock(int64_t positions) {
    if (m_.tp2()) {
        kv_trim_tp2(positions);
        return;
    }
    positions = std::max<int64_t>(positions, 0);
    cells_valid_ = std::min(cells_valid_, positions);
    if (m_.vram_loan()) {
        if (positions == 0) stale_ = false;
        return;   // keep the backing promised to this slot for the duration of the loan
    }
    if (positions >= backed_) return;
    cudaStreamSynchronize(stream_);
    const uint64_t had = pk_.backing();
    if (idle_kv_keep_on_trim(positions, m_.slots(), pk_.usable(), m_.vram_loan())) {
        {
            const std::lock_guard<std::mutex> lk(m_.sessions_mu());
            // Keep fixed state and the first cell granule mapped for immediate slot reuse;
            // excess cell granules return now, and reclaim_idle_kv() releases the rest on pressure.
            pk_.trim(1, m_.kv_pool());
            backed_ = 0;
            idle_kept_ = pk_.backed() > 0;
            stale_ = false;
        }
        if (pk_.backing() < had && m_.experts()) m_.experts()->rearm_copies();
        return;
    }
    if (positions == 0) {
        const std::lock_guard<std::mutex> lk(m_.sessions_mu());
        idle_kept_ = false;
    }
    pk_.trim(positions, m_.kv_pool());
    backed_ = positions;
    if (positions == 0) stale_ = false;   // the conversation left the card: the next starts at 0 or is restored
    if (pk_.backing() < had && m_.experts()) m_.experts()->rearm_copies();
}
