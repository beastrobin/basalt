#pragma once

#include "basalt/model/adapter.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <cstdint>
#include <limits>
#include <vector>

namespace bb88_tb_text {

// The native M170 scheduler has no draft windows. Explicit zero has stock
// --spec 0 semantics in that lane only; legacy callers still default to five.
struct SpecPlan {
    int requested;
    bool given;
    bool valid;
};
inline SpecPlan spec_plan(int requested, int slots, bool blood_scheduler,
                          bool speculative, bool adaptive, int override_width,
                          bool shared_engine, bool legacy_given) {
    const bool native_tb = slots > 1 && !blood_scheduler;
    if (native_tb && requested == 0) {
        // The legacy shared-engine identity does not include this option.
        // Refuse a conflicting start rather than silently attaching another plan.
        if (speculative || adaptive || override_width > 0 || shared_engine)
            return {0, true, false};
        return {0, true, true};
    }
    const int legacy = requested > 0 ? requested : 5;
    return {legacy, legacy_given, legacy >= 2};
}

struct ReadState { bool open = false; };
inline bool start(bool native_explicit_zero, bool has_images, int active,
                  int64_t pos, int64_t remaining, int64_t short_read) {
    return native_explicit_zero && !has_images && active == 1 &&
           pos == 0 && remaining > short_read;
}
enum class Status { More, Done, Cancelled, Failed, Refused };
struct StepResult { Status status; std::string error; };
template<class Session>
inline void close(Session& session, ReadState& state) {
    if (!state.open) return;
    state.open = false;
    session.end_prompt();
}

template<class Session, class Stop>
StepResult step(Session& session, ReadState& state, const std::vector<int32_t>& ids,
                int64_t& pos, int64_t& remaining, int64_t chunk_cap, bool others, Stop stop) {
    // Include the final token in the original vector but never in the read:
    // Qwen slot_read derives ids32=tokens-pos and indexes the decode seed.
    constexpr auto max_int = (int64_t)std::numeric_limits<int>::max();
    if (ids.empty() || ids.size() > (size_t)max_int || pos < 0 ||
        remaining <= 0 || pos > (int64_t)ids.size()-1 ||
        remaining != (int64_t)ids.size()-1-pos || chunk_cap <= 0 ||
        chunk_cap > max_int || (!state.open && pos != 0)) {
        close(session, state);
        return {Status::Failed, "invalid text prefill span"};
    }
    if (stop()) {
        close(session, state);
        return {Status::Cancelled, {}};
    }
    if (!state.open) {
        session.prefill_from(0, false);
        state.open = true;
    }
    const int64_t chunk = std::min(chunk_cap, remaining);
    basalt::model::PrefillRequest pr;
    pr.tokens = ids.data() + pos;
    pr.pos = pos;
    pr.n_tokens = (int)chunk;
    pr.total_tokens = (int)remaining;
    pr.rows_after = remaining - chunk;
    pr.more = pr.rows_after > 0;
    // Admissions can happen between the bounded passes. Permit the stock
    // read_pause to settle the loan before any intervening windows. A sole,
    // complete read (including the 195-token case) has neither flag set.
    pr.between = pr.more;
    pr.others = others;
    pr.stop = stop;
    const auto r = session.prefill_chunk(pr);
    if (stop()) {
        close(session, state);
        return {Status::Cancelled, {}};
    }
    if (!r.ok()) {
        close(session, state);
        return {r.status == basalt::model::Status::Refused ? Status::Refused : Status::Failed,
                r.message};
    }
    pos += chunk;
    remaining -= chunk;
    if (remaining > 0) return {Status::More, {}};
    close(session, state);
    return {Status::Done, {}};
}

// Called only by the device-owner under the mailbox pass lock. Keep already
// terminal slots and every ring untouched; active count follows the state edge.
template<class Session, class Slot, class Active>
bool terminalize(Session& session, Slot& slot, Active& active, int terminal) {
    if (slot.state != 1) return false;
    // A slot can own one prompt-path loan (text or image). Clear both flags
    // before returning it; even an invalid simultaneous flag cannot double-end.
    if (slot.stock_text_read.open || slot.vision_read.open) {
        slot.stock_text_read.open = false;
        slot.vision_read.open = false;
        session.end_prompt();
    }
    slot.in_prefill = false;
    slot.state = terminal;
    active.fetch_sub(1);
    return true;
}

// Release deliberately sets the asynchronous quit atomic without taking the
// pass lock, so a notify can land after the predicate observed false but before
// the condition variable actually waits. Bound both TB waits: recheck the
// predicate even if that notify was lost, while real ring/admission changes
// still wake immediately under the mailbox lock.
template<class Ready>
bool wait_for_progress(std::condition_variable& cv, std::unique_lock<std::mutex>& lock,
                       Ready ready) {
    return cv.wait_for(lock, std::chrono::milliseconds(20), ready);
}

// Native TB performs GPU passes while owning the pass mutex. std::mutex
// does not guarantee fair reacquisition; without a handoff a fast producer
// can starve actual HTTP admission/poll until a whole request has ended.
// Only real contention announces an operation. One completed host operation
// is enough at a pass boundary: do not wait for an endlessly replenished
// queue of pollers. The existing bounded wait covers asynchronous quit and
// a notification racing the predicate.
struct HostHandoff {
    std::atomic<uint64_t> announced{0}, completed{0};
    template<class Stop>
    bool before_pass(std::condition_variable& cv, std::unique_lock<std::mutex>& lock, Stop stop) {
        const uint64_t done = completed.load(std::memory_order_acquire);
        if (announced.load(std::memory_order_acquire) == done) return false;
        return wait_for_progress(cv, lock, [&] {
            return completed.load(std::memory_order_acquire) != done || stop();
        });
    }
};

// Same mailbox mutex, same ownership. Announce only after a failed try_lock;
// publish completion after releasing the lock, including early returns.
// A null handoff retains the ordinary blocking lock (serial/M174).
class HostLock {
    std::unique_lock<std::mutex> lock_;
    std::condition_variable& cv_;
    HostHandoff* handoff_;
    bool announced_ = false;
    void complete() noexcept {
        if (!announced_) return;
        announced_ = false;
        handoff_->completed.fetch_add(1, std::memory_order_release);
        cv_.notify_all();
    }
public:
    HostLock(std::mutex& m, std::condition_variable& cv, HostHandoff* handoff)
        : lock_(m, std::defer_lock), cv_(cv), handoff_(handoff) {
        if (!handoff_) { lock_.lock(); return; }
        if (lock_.try_lock()) return;
        handoff_->announced.fetch_add(1, std::memory_order_release);
        announced_ = true;
        try { lock_.lock(); }
        catch (...) { complete(); throw; }
    }
    HostLock(const HostLock&) = delete;
    HostLock& operator=(const HostLock&) = delete;
    ~HostLock() { unlock(); }
    void unlock() {
        if (lock_.owns_lock()) lock_.unlock();
        complete();
    }
    bool owns_lock() const noexcept { return lock_.owns_lock(); }
};

enum class RingAction { Published, Wait, Quit, Invalid };
// Same helper is used for the actual TB producer and the CPU lifecycle
// contract. Caller owns the pass lock; a full ring never writes a byte.
template<class Slot>
RingAction publish_ring(Slot& slot, int cap, int32_t token, bool quit) {
    if (quit) return RingAction::Quit;
    if (cap <= 0 || slot.ring_count < 0 || slot.ring_count > cap ||
        slot.ring_head < 0 || slot.ring_head >= cap) return RingAction::Invalid;
    if (slot.ring_count == cap) return RingAction::Wait;
    const size_t at = (size_t)(((int64_t)slot.ring_head + slot.ring_count) % cap);
    slot.ring[at] = token;
    ++slot.ring_count;
    return RingAction::Published;
}

inline uint64_t token_hash(const std::vector<int32_t>& ids) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (const auto id : ids) {
        const uint32_t v = (uint32_t)id;
        for (unsigned bit = 0; bit < 32; bit += 8) {
            h ^= (v >> bit) & 255u;
            h *= 1099511628211ull;
        }
    }
    return h;
}
} // namespace bb88_tb_text
