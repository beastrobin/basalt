// src/models/qwen4exp/prefill/staging.cpp - the prompt's expert stager: its reader threads and its jobs (staging.hpp).
#include "staging.hpp"
#include "basalt/core/m264_blood_qwen4_stage_plan.hpp"

namespace basalt::prefill {

bool Stager::init(size_t blob_bytes, int nthreads) {
    cudaGetDevice(&device);
    buf.assign((size_t) kRing, nullptr);
    pinned.assign((size_t) kRing, 0);
    dma_done.assign((size_t) kRing, nullptr);
    pageable.resize(kRing);
    for (int i = 0; i < kRing; ++i) {
        pinned[i] = cudaHostAlloc((void**) &buf[i], blob_bytes, cudaHostAllocDefault) == cudaSuccess;
        if (!pinned[i]) {
            cudaGetLastError();
            pageable[(size_t) i].resize(blob_bytes);
            buf[i] = pageable[(size_t) i].data();
        }
        if (cudaEventCreateWithFlags(&dma_done[i], cudaEventDisableTiming) != cudaSuccess) return false;
    }
    for (int t = 0; t < nthreads; ++t) threads.emplace_back([this] { work(); });
    return true;
}

Stager::~Stager() {
    finish();
    { std::lock_guard<std::mutex> lk(mu); quit = true; }
    cv.notify_all();
    for (auto& t : threads) t.join();
    const core::OnDevice od(device);
    for (size_t i = 0; i < dma_done.size(); ++i)
        if (dma_done[i]) cudaEventDestroy(dma_done[i]);
    for (size_t i = 0; i < buf.size(); ++i)
        if (buf[i] && i < pinned.size() && pinned[i]) cudaFreeHost(buf[i]);
}

void Stager::work() {
    cudaSetDevice(device);
    uint32_t seen = 0;
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return quit || gen != seen; });
            if (quit) return;
            seen = gen;
        }
        for (;;) {
            active.fetch_add(1, std::memory_order_acq_rel);
            const int j = claim(seen);
            if (j < 0) { active.fetch_sub(1, std::memory_order_acq_rel); break; }
            const int b = j % kRing;
            if (j >= kRing)   // job j - kRing's DMA from this buffer is queued
                while (!abort.load(std::memory_order_acquire) && issued.load(std::memory_order_acquire) <= j - kRing)
                    std::this_thread::yield();
            if (abort.load(std::memory_order_acquire)) {
                active.fetch_sub(1, std::memory_order_acq_rel);
                break;
            }
            // and done - for a generation's first kRing jobs that is the previous generation's last DMA from
            // the buffer, which nothing else waits for when a chunk ends without a sync (no MTP) or the DMA
            // was a ring entry the routing skipped (an event never recorded returns at once)
            cudaEventSynchronize(dma_done[b]);
            const Job& jb = jobs[(size_t) j];
            if (jb.fd >= 0) {
                if (!read_file(jb, buf[b])) std::memcpy(buf[b], jb.src, jb.bytes);   // the mapping as the fallback
            } else {
                const size_t a = (size_t) j + kAhead;
                if (a < jobs.size() && jobs[a].fd < 0) basalt::platform::advise_willneed(jobs[a].src, jobs[a].bytes);
                std::memcpy(buf[b], jb.src, jb.bytes);
            }
            ready[(size_t) j].store(1, std::memory_order_release);
            core::progress_beat();   // an expert's blob is on its way: the drive is behind us, not stopped
            active.fetch_sub(1, std::memory_order_acq_rel);
        }
    }
}

bool Stager::read_file(const Job& jb, uint8_t* dst) {
    size_t done = 0;
    while (done < jb.bytes) {
        // One chunk per call, so a count short of the rest is normal and this loop picks up where it stopped.
        const int64_t n = basalt::platform::pread(jb.fd, dst + done, jb.bytes - done, jb.off + done);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        done += (size_t) n;
    }
    return true;
}

int Stager::claim(uint32_t g) {
    uint64_t cur = head.load(std::memory_order_acquire);
    for (;;) {
#ifdef BLOOD_M264_QWEN4_STAGE_PLAN
        if (basalt::core::m264::blood_qwen4_stage_plan_enabled() && basalt::core::m264::dll_ok()) {   // M278: dll health gate
            const auto sp = basalt::core::m264::blood_stager_plan(0, (uint64_t) kRing, 0, 0, 0, 0, cur);
            if (basalt::core::m264::m264_last_status() == basalt::core::m264::M264Status::Ok) {   // M281: a real blood plan
                if ((uint32_t) sp.dec_gen != g) return -1;
                const int n = (int) sp.dec_n, j = (int) sp.dec_j;
                if (j >= n) return -1;
                if (head.compare_exchange_weak(cur, cur + 1, std::memory_order_acq_rel, std::memory_order_acquire))
                    return j;
                continue;
            }
            // M281: a blood infra failure (BloodErr/Truncated/Exc) is NOT a valid zero plan - fall through
            // to the stock decode below (a live Stager), don't return -1 on the zero default's dec_gen=0.
        }
#endif
        if ((uint32_t) (cur >> 32) != g) return -1;
        const int n = (int) ((cur >> 16) & 0xffff), j = (int) (cur & 0xffff);
        if (j >= n) return -1;
        if (head.compare_exchange_weak(cur, cur + 1, std::memory_order_acq_rel, std::memory_order_acquire)) return j;
    }
}

void Stager::start(std::vector<Job>&& js) {
    if (js.empty()) return;
    std::lock_guard<std::mutex> lk(mu);
    jobs = std::move(js);
    if (ready_cap < jobs.size()) {
        ready_cap = jobs.size() * 2;
        ready.reset(new std::atomic<int>[ready_cap]);
    }
    for (size_t i = 0; i < jobs.size(); ++i) ready[i].store(0, std::memory_order_relaxed);
    bool any_file = false;
    for (size_t i = 0; i < jobs.size(); ++i) {
        if (jobs[i].fd >= 0) any_file = true;
        else if (i < kAhead) basalt::platform::advise_willneed(jobs[i].src, jobs[i].bytes);
    }
    while (any_file && (int) threads.size() < kIoThreads) threads.emplace_back([this] { work(); });
    abort.store(false, std::memory_order_relaxed);
    issued.store(0);
    ++gen;
#ifdef BLOOD_M264_QWEN4_STAGE_PLAN
    if (basalt::core::m264::blood_qwen4_stage_plan_enabled() && basalt::core::m264::dll_ok()) {   // M278: dll health gate
        const auto sp = basalt::core::m264::blood_stager_plan(0, (uint64_t) kRing, (uint64_t) gen,
                                                              (uint64_t) jobs.size(), 0, 0, 0);
        // M281: a real blood plan's claim; on a blood infra failure fall back to the stock encoding
        // (gen<<32 | n<<16), not the zero default's claim=0 (a dead Stager).
        head.store(basalt::core::m264::m264_last_status() == basalt::core::m264::M264Status::Ok
                       ? sp.claim
                       : ((uint64_t) gen << 32 | (uint64_t) jobs.size() << 16), std::memory_order_release);
    } else {
        head.store((uint64_t) gen << 32 | (uint64_t) jobs.size() << 16, std::memory_order_release);
    }
#else
    head.store((uint64_t) gen << 32 | (uint64_t) jobs.size() << 16, std::memory_order_release);
#endif
    cv.notify_all();
}

const uint8_t* Stager::wait(int j) {
    while (!ready[(size_t) j].load(std::memory_order_acquire)) std::this_thread::yield();
#ifdef BLOOD_M264_QWEN4_STAGE_PLAN
    if (basalt::core::m264::blood_qwen4_stage_plan_enabled()) {
        const auto sp = basalt::core::m264::blood_stager_plan(0, (uint64_t) kRing, 0, 0, 0, (uint64_t) j, 0);
        return buf[(size_t) sp.buf_index];
    }
#endif
    return buf[j % kRing];
}

cudaError_t Stager::issued_one(int j, cudaStream_t copy) {
#ifdef BLOOD_M264_QWEN4_STAGE_PLAN
    const size_t bidx = basalt::core::m264::blood_qwen4_stage_plan_enabled()
                            ? (size_t) basalt::core::m264::blood_stager_plan(0, (uint64_t) kRing, 0, 0, 0,
                                                                             (uint64_t) j, 0).buf_index
                            : (size_t) (j % kRing);
#else
    const size_t bidx = (size_t) (j % kRing);
#endif
    const cudaError_t e = cudaEventRecord(dma_done[bidx], copy);
    if (e == cudaSuccess) issued.store(j + 1, std::memory_order_release);
    return e;
}

void Stager::finish() {
    head.store((uint64_t) gen << 32, std::memory_order_release);   // n = 0: nothing more to claim
    abort.store(true, std::memory_order_release);
    while (active.load(std::memory_order_acquire) != 0) std::this_thread::yield();
}

Stager::Job make_job(core::ExpertSource& src, int64_t l, int32_t e, const uint8_t* b, size_t bytes) {
    Stager::Job j{b, bytes};
    int fd = -1;
    uint64_t off = 0;
    if (src.file_extent(l, e, fd, off)) { j.fd = fd; j.off = off; }
    return j;
}

}  // namespace basalt::prefill
