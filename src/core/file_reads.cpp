// src/core/file_reads.cpp - expert blobs read from the pack into RAM places, off the caller's thread.
#include "basalt/core/file_reads.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/core/m318_blood_direct_read.hpp"
#include "basalt/core/m322_blood_filedreads_consumer.hpp"
#include "basalt/core/m325_blood_staged_batch.hpp"
#include "basalt/core/sol_filereads_buffered.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <exception>
#include <limits>

namespace basalt::core {
namespace {

constexpr uint32_t kPiece = 256u << 10;  // split even a single routed expert across the issuing threads
constexpr int kDepth = 96;               // pieces in flight: dst-aligned pieces hold no staging buffer to wait behind
constexpr int kReaders = 8;              // threads issuing the reads
constexpr uint64_t kAlign = platform::DirectFile::alignment();
constexpr size_t kStage = kPiece + kAlign;   // a piece and the alignment its ends round out to

}  // namespace

FileReads::~FileReads() {
    if (thread_.joinable()) {
        std::string e;
        wait(e);
        {
            std::lock_guard<std::mutex> g(mu_);
            quit_ = true;
        }
        cv_.notify_all();
        thread_.join();
    }
    direct_.close();
    platform::free_aligned(stage_);
}

bool FileReads::open(const std::string& path, int fd, std::string& err, platform::FileCache cache) {
    fd_ = fd;
    std::string why;
    if (direct_.open(path, why, kReaders, cache, fd)) {
        if (direct_.needs_alignment()) {   // otherwise every piece lands in its place
            stage_ = (uint8_t*) platform::alloc_aligned(kStage * kDepth, kAlign);
            if (stage_ == nullptr) {
                err = "cannot allocate the file read buffers";
                return false;
            }
        }
    } else {
        basalt::log::warn("basalt", "file experts read through the file cache: %s", why.c_str());
    }
    try {
        thread_ = std::thread([this] { run(); });
    } catch (const std::exception& e) {
        err = std::string("cannot start the file read thread: ") + e.what();
        return false;
    }
    return true;
}

void FileReads::start(const std::vector<Blob>& blobs) {
    {
        std::lock_guard<std::mutex> g(mu_);
        batch_ = blobs;
        for (const Blob& blob : batch_)
            if (blob.state) blob.state->store(State::Pending, std::memory_order_relaxed);
        ready_ = true;
        done_ = false;
    }
    cv_.notify_all();
    started_ = true;
}

bool FileReads::wait(std::string& err) {
    if (!started_) return true;
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return done_; });
    started_ = false;
    if (ok_) return true;
    ok_ = true;
    err = "cannot read an expert from the pack";
    return false;
}

bool FileReads::wait_one(const ReadState& state, std::string& err) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return done_ || state.load(std::memory_order_acquire) != State::Pending; });
    if (state.load(std::memory_order_acquire) == State::Ready) return true;
    err = "cannot read an expert from the pack";
    return false;
}

int FileReads::next_landed(const ReadState* states, const int* index, bool* reading, bool* landed, int n,
                           std::size_t state_count) {
    if (n <= 0) return 0;
    if (!reading || !landed) return -1;
    const auto state_at = [&](int i) -> const ReadState* {
        // This is called only for an active entry in the observed prefix.
        if (!states || !index || index[i]<0 || (std::size_t)index[i]>=state_count) return nullptr;
        return &states[index[i]];
    };
    for (;;) {
#if defined(BLOOD_M322_FILEREADS_CONSUMER) && BLOOD_M322_FILEREADS_CONSUMER
        if (n <= (int)m322::kMaxEntries && reading != landed && m322::blood_enabled()) {
            std::array<uint64_t,m322::kMaxEntries> st{},rd{};
            std::array<const ReadState*,m322::kMaxEntries> at{};
            // Acquire only active entries, in order, and stop at the first
            // failure. No state/index read for an inactive or suffix entry.
            for (int i=0;i<n;++i) {
                if (!reading[i]) continue;
                rd[i]=1;
                at[i]=state_at(i);
                const auto v=at[i]?uint64_t(at[i]->load(std::memory_order_acquire)):2;
                st[i]=v<=2?v:2;
                if (st[i]==2) break;
            }
            m322::ConsumerMarkPlan plan;
            if (!m322::filereads_consumer_plan(uint64_t(n),st.data(),rd.data(),plan))
                plan=m322::stock_mark(uint64_t(n),st.data(),rd.data());
            // Exactly the stock-observed prefix, including false mark at
            // failure itself; no mutation after first failure. A failed
            // ABI uses this same acquire snapshot, not a second sweep.
            for (uint64_t i=0;i<plan.processed;++i) {
                landed[i]=(plan.ready_mask&(uint64_t{1}<<i))!=0;
                if (landed[i])reading[i]=false;
            }
            if (plan.failed)return -1;
            if (plan.count||plan.first_pending_entry==m322::kNone)return int(plan.count);
            const ReadState* pending=at[plan.first_pending_entry];
            if (!pending)return -1;
            if (std::string err; !wait_one(*pending,err))return -1;
            continue;
        }
#endif
        const ReadState* first_pending = nullptr;
        int count = 0;
        for (int i = 0; i < n; ++i) {
            landed[i] = false;
            if (!reading[i]) continue;
            const ReadState* state = state_at(i);
            if (!state)return -1;
            switch (state->load(std::memory_order_acquire)) {
                case State::Pending:
                    if (!first_pending) first_pending = state;
                    break;
                case State::Ready:
                    reading[i] = false;
                    landed[i] = true;
                    ++count;
                    break;
                case State::Failed:
                default:
                    return -1;
            }
        }
        if (count > 0 || !first_pending) return count;
        if (std::string err; !wait_one(*first_pending, err)) return -1;
    }
}

void FileReads::complete(const Blob& blob, bool ok) {
    if (!blob.state) return;
    {
        std::lock_guard<std::mutex> lock(mu_);
        blob.state->store(ok ? State::Ready : State::Failed, std::memory_order_release);
    }
    cv_.notify_all();
}

void FileReads::run() {
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
        cv_.wait(lk, [&] { return quit_ || ready_; });
        if (quit_) return;
        ready_ = false;
        lk.unlock();
        const bool direct_open=direct_.is_open();
        bool ok;
#if defined(BLOOD_SOL_FILEREADS_BUFFERED) && BLOOD_SOL_FILEREADS_BUFFERED
        // Native snapshot is the actual batch, not a reconstructed piece loop.
        // If the checked plan is unavailable, choose from this same snapshot.
        namespace sb=sol_buffered;
        if(sb::enabled()&&batch_.size()<=sb::max_blobs){
            sb::BatchInput input{};sb::BatchOutput plan{};
            input[0]=sb::version;input[1]=batch_.size();input[2]=direct_open?1:0;
            if(!direct_open){
                for(size_t i=0;i<batch_.size();++i){
                    const Blob& b=batch_[i];input[4+4*i]=b.off;input[5+4*i]=b.bytes;
                    input[6+4*i]=b.dst?1:0;input[7+4*i]=b.state?1:0;
                }
            }
            const bool planned=sb::batch(input,plan);
            if(planned&&plan[3]==0){
                // Order and all spans/indices were validated before executing any.
                // A failed read publishes Failed and does not prevent later reads.
                sb::FinishInput actual{};actual[0]=sb::version;actual[1]=plan[5];
                bool stock_ok=true;
                for(size_t i=0;i<plan[5];++i){
                    const auto q=6+5*i;const Blob& b=batch_[size_t(plan[q])];
                    const auto op=static_cast<sb::Action>(plan[q+3]);
                    const bool landed=op==sb::Action::ZeroReady||
                        (op==sb::Action::Read&&platform::pread_all(fd_,b.dst,plan[q+2],plan[q+1]));
                    if(plan[q+4])complete(b,landed);
                    actual[4+i]=landed?1:0;stock_ok=stock_ok&&landed;
                }
                sb::note_plan_consumed();
                // Aggregate only actual landed outcomes. Failure of this second
                // ABI must never repeat IO or publish any completion a second time.
                sb::FinishOutput done{};
                if(sb::finish(actual,done)){ok=done[4]!=0;sb::note_finish_consumed();}
                else ok=stock_ok;
            }else if(planned){
                ok=read_direct(batch_);sb::note_plan_consumed();
            }else ok=direct_open?read_direct(batch_):read_buffered(batch_);
        }else
#endif
        {ok=direct_open?read_direct(batch_):read_buffered(batch_);}
        lk.lock();
        ok_ = ok;
        done_ = true;
        cv_.notify_all();
    }
}

bool FileReads::read_buffered(const std::vector<Blob>& blobs) {
    bool ok = true;
    for (const Blob& b : blobs) {
        // Preserve legal stock reads; reject impossible signed file spans
        // before native I/O, but still complete the rest of the batch.
        const bool landed = b.bytes == 0 || (sol_buffered::valid_span(b.off,b.bytes,b.dst!=nullptr)
            && platform::pread_all(fd_, b.dst, b.bytes, b.off));
        complete(b, landed);
        ok = ok && landed;
    }
    return ok;
}

// Each blob in pieces split at page boundaries. If the file needs no alignment, a piece's exact bytes land in their place.
// Otherwise a piece rounds out to whole pages: one that cannot land in place goes to a staging buffer, its wanted bytes
// are copied to their place and the buffer takes the next piece.
// A blob is ready only if all its pieces land.
// A piece the direct read fails goes through the file cache.
bool FileReads::read_direct(const std::vector<Blob>& blobs) {
    struct Progress {
        size_t pending = 0;
        bool ok = true;
    };
    std::vector<Progress> progress(blobs.size());
    const bool aligned = direct_.needs_alignment();
    pieces_.clear();
    // Stock's end/round/loop arithmetic must not wrap even if the optional
    // planner refuses malformed inputs. No IO or pointer arithmetic before validation.
    constexpr auto max_u = std::numeric_limits<uint64_t>::max();
    for (const Blob& b : blobs) {
        if (b.bytes && (!b.dst || b.off > max_u - b.bytes ||
                        b.off + b.bytes > max_u - kPiece - kAlign)) {
            for (const Blob& v : blobs) complete(v, v.bytes == 0);
            return false;
        }
    }
#if defined(BLOOD_M318_DIRECT_READ) && BLOOD_M318_DIRECT_READ
    bool m318_planned = false;
    if (m318::blood_enabled()) {
        std::vector<m318::BlobIn> bin;
        bin.reserve(blobs.size());
        for (const Blob& b : blobs)
            bin.push_back({b.off, b.bytes, (uint64_t) (reinterpret_cast<uintptr_t>(b.dst) % kAlign)});
        m318::PlanResult pr;
        if (m318::direct_read_plan(bin, kAlign, kPiece, aligned, kDepth, pr)) {
            // A zero-byte blob lands immediately with no pieces, exactly as the stock splitting loop does.
            for (size_t i = 0; i < blobs.size(); ++i)
                if (blobs[i].bytes == 0) complete(blobs[i], true);
            pieces_.clear();
            progress.assign(blobs.size(), Progress());
            for (const auto& pc : pr.pieces) {
                uint8_t* dst = blobs[(size_t) pc.blob].dst + pc.dst_off;
                pieces_.push_back({pc.from, (uint32_t) pc.length, (uint32_t) pc.skip, (uint32_t) pc.copy, dst,
                                   pc.direct != 0, (size_t) pc.blob});
            }
            for (size_t i = 0; i < blobs.size(); ++i) progress[i].pending = pr.pending[i];
            m318_planned = true;
        }
    }
    if (!m318_planned)
#endif
    {
        for (size_t i = 0; i < blobs.size(); ++i) {
            const Blob& b = blobs[i];
            if (b.bytes == 0) { complete(b, true); continue; }
            const uint64_t end = b.off + b.bytes;
            for (uint64_t at = b.off / kAlign * kAlign; at < end; at += kPiece) {
                const uint64_t lo = std::max(at, b.off), hi = std::min(at + kPiece, end);
                const uint64_t from = aligned ? at : lo;
                const uint64_t stop = aligned ? (hi + kAlign - 1) / kAlign * kAlign : hi;
                uint8_t* dst = b.dst + (lo - b.off);
                const bool direct = from == lo && stop == hi &&
                                    (!aligned || (reinterpret_cast<uintptr_t>(dst) % kAlign) == 0);
                pieces_.push_back({from, (uint32_t) (stop - from), (uint32_t) (lo - from), (uint32_t) (hi - lo), dst, direct, i});
                ++progress[i].pending;
            }
        }
    }
    bool ok = true;
    const auto landed = [&](const Piece& p, bool success) {
        Progress& b = progress[p.blob];
        b.ok = b.ok && success;
        ok = ok && success;
        if (--b.pending == 0) complete(blobs[p.blob], b.ok);
    };
    const auto by_cache = [&](const Piece& p) { landed(p, platform::pread_all(fd_, p.dst, p.copy, p.at + p.skip)); };
    size_t next = 0;
    int in_flight = 0;
    int piece_of[kDepth] = {};
    bool active[kDepth] = {};
    std::string err;
    // Queue the free destinations together. A partial submission owns exactly its accepted prefix.
    int free_buf[kDepth];
    int available = kDepth;
    for (int i = 0; i < kDepth; ++i) free_buf[i] = i;
#if defined(BLOOD_M325_STAGED_BATCH) && BLOOD_M325_STAGED_BATCH
    static_assert(kDepth == m325::depth);
    const bool m325_on = m325::blood_enabled();
    const auto queue_plan = [&](m325::Event ev, int buf, m325::Plan& p) {
        return m325_on && m325::resolve(m325::snapshot(ev, pieces_.size(),
            available, next, in_flight, buf, free_buf, piece_of, active), p);
    };
#endif
    const auto refill = [&]() {
        while (available && next < pieces_.size()) {
            platform::ReadRequest requests[kDepth];
            size_t count = std::min((size_t) available, pieces_.size() - next);
#if defined(BLOOD_M325_STAGED_BATCH) && BLOOD_M325_STAGED_BATCH
            m325::Plan p;
            const bool planned = queue_plan(m325::Event::Refill, 0, p);
            if (planned) count = (size_t)p.count;
#endif
            for (size_t j = 0; j < count; ++j) {
                int buf = free_buf[available - 1 - (int) j];
                size_t pi = next + j;
#if defined(BLOOD_M325_STAGED_BATCH) && BLOOD_M325_STAGED_BATCH
                if (planned) { buf = (int)p.buffer[j]; pi = (size_t)p.piece[j]; }
#endif
                const Piece& pc = pieces_[pi];
                uint8_t* into = pc.direct ? pc.dst : stage_ + (size_t) buf * kStage;
                requests[j] = {pc.at, into, pc.length, (uint64_t) buf};
            }
            const size_t queued = direct_.submit_batch(requests, count, err);
#if defined(BLOOD_M325_STAGED_BATCH) && BLOOD_M325_STAGED_BATCH
            if (planned) {
                // The OS owns the actual accepted prefix. Never assume a full submit.
                for (size_t j = 0; j < queued; ++j) {
                    const int buf = (int)p.buffer[j];
                    piece_of[buf] = (int)p.piece[j];
                    active[buf] = true;
                }
                if (queued == count) {
                    available = (int)p.available; next = (size_t)p.next; in_flight = (int)p.in_flight;
                } else {
                    available -= (int)queued; next += queued; in_flight += (int)queued;
                }
            } else
#endif
            {
                for (size_t j = 0; j < queued; ++j) {
                    const int buf = free_buf[--available];
                    piece_of[buf] = (int) next++;
                    active[buf] = true;
                    ++in_flight;
                }
            }
            if (queued < count) by_cache(pieces_[next++]);
        }
    };
    refill();
    platform::Completion done[kDepth];
    while (in_flight > 0) {
        const int n = direct_.wait(done, kDepth, -1);
        if (n <= 0) {
            direct_.close();
#if defined(BLOOD_M325_STAGED_BATCH) && BLOOD_M325_STAGED_BATCH
            m325::Plan p;
            if (queue_plan(m325::Event::WaitFail, 0, p)) {
                for (size_t j = 0; j < p.count; ++j) {
                    by_cache(pieces_[(size_t)p.piece[j]]);
                    active[(size_t)p.buffer[j]] = false;
                }
                for (size_t pi = (size_t)p.range_start; pi < p.next; ++pi) by_cache(pieces_[pi]);
                available = (int)p.available; next = (size_t)p.next; in_flight = (int)p.in_flight;
                break;
            }
#endif
            for (int buf = 0; buf < kDepth; ++buf) {
                if (active[buf]) {
                    by_cache(pieces_[(size_t) piece_of[buf]]);
                    active[buf] = false;
                }
            }
            while (next < pieces_.size()) by_cache(pieces_[next++]);
            break;
        }
        for (int c = 0; c < n; ++c) {
            if (done[c].tag == platform::DirectFile::WAKE_TAG) continue;
            if (done[c].tag >= (uint64_t) kDepth) continue;
            const int buf = (int) done[c].tag;
            if (!active[buf]) continue;
            size_t pi = (size_t)piece_of[buf];
            int ret_buf = buf;
            int available_after = available + 1;
            int flight_after = in_flight - 1;
#if defined(BLOOD_M325_STAGED_BATCH) && BLOOD_M325_STAGED_BATCH
            m325::Plan queue;
            // Resolve from the still-active pre-completion snapshot.
            if (queue_plan(m325::Event::Completion, buf, queue)) {
                pi = (size_t)queue.piece[0]; ret_buf = (int)queue.buffer[0];
                available_after = (int)queue.available; flight_after = (int)queue.in_flight;
                next = (size_t)queue.next;
            }
#endif
            const Piece& p = pieces_[pi];
            active[buf] = false;
            in_flight = flight_after;
            const auto return_buffer = [&]() {
                free_buf[available] = ret_buf;
                available = available_after;
            };
#if defined(BLOOD_M318_DIRECT_READ) && BLOOD_M318_DIRECT_READ
            if (m318_planned) {
                m318::StepResult st;
                const bool valid = m318::complete_step(0, done[c].ok ? 1 : 0, done[c].bytes,
                    p.direct ? 1 : 0, p.skip, p.copy, p.length, progress[p.blob].pending,
                    progress[p.blob].ok ? 1 : 0, 0, st);
                if (valid) {
                    if (st.branch == 0 || st.branch == 1) {
                        if (st.branch == 1)
                            std::memcpy(p.dst, stage_ + (size_t) buf * kStage + p.skip, p.copy);
                        progress[p.blob].ok = st.blob_ok_after != 0;
                        progress[p.blob].pending = st.pending_after;
                        if (st.blob_complete) complete(blobs[p.blob], progress[p.blob].ok);
                    } else {
                        const bool pread_ok = platform::pread_all(fd_, p.dst, p.copy, p.at + p.skip);
                        m318::StepResult st2;
                        if (m318::complete_step(1, 0, 0, p.direct ? 1 : 0, p.skip, p.copy, p.length,
                            progress[p.blob].pending, progress[p.blob].ok ? 1 : 0, pread_ok ? 1 : 0, st2)) {
                            progress[p.blob].ok = st2.blob_ok_after != 0;
                            ok = ok && pread_ok;
                            progress[p.blob].pending = st2.pending_after;
                            if (st2.blob_complete) complete(blobs[p.blob], progress[p.blob].ok);
                        } else {
                            // Retry already executed: only land its actual result, never issue it again.
                            landed(p, pread_ok);
                        }
                    }
                    return_buffer();
                    continue;
                }
                // No state/IO changed: use the exact stock completion below.
            }
#endif
            if (done[c].ok && p.direct && done[c].bytes == p.length) landed(p, true);
            else if (done[c].ok && !p.direct && done[c].bytes >= p.skip + p.copy) {
                std::memcpy(p.dst, stage_ + (size_t) buf * kStage + p.skip, p.copy);
                landed(p, true);
            }
            else by_cache(p);
            return_buffer();
        }
        refill();
    }
    return ok;
}

}  // namespace basalt::core
