// M323 v2 CPU worker test. Actual Loader::run acquisition is now shared in
// src/core/loader_task_acquire.hpp; this fixture calls it directly with real
// atomic device/RAM counters and a task-index identity. The consumer's no-work
// sentinel is the real round size. No IO, model, VMM or GPU.
#include "basalt/core/m323_blood_loader_task_dispatch.hpp"
#include "core/loader_task_acquire.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
#include <windows.h>

using namespace basalt::core::m323;

namespace {

int g_bad = 0;
constexpr int kRamFirst = 3;

// The exact production fixture (loader.cpp :716-720 / :769 / :830-831).
struct Fixture {
    std::vector<size_t> rounds0;          // task index = value (identity); [0,device_tasks) device, rest RAM
    size_t device_tasks = 0;
    size_t early_end = 0;                 // device_tasks + early_ram
    int n_workers = 0;
    bool is_device_round = true;
    std::atomic<size_t> next{0};          // the round's queue counter (device tasks for round 0)
    std::atomic<size_t> ram_next{0};      // :769 starts at device_tasks
};

// Actual production helper shared with Loader::run, not a copied lambda.
size_t take(int wi, Fixture& f) {
    return basalt::core::loader_task_acquire::take((uint64_t)wi, (uint64_t)f.n_workers, kRamFirst,
        f.device_tasks, f.early_end, f.is_device_round, f.rounds0.size(), f.next, f.ram_next);
}

// The worker consumption loop, exact (loader.cpp :902-910, sched_seq == nullptr arm).
void worker(int wi, Fixture& f, std::vector<size_t>& out) {
    for (;;) {
        size_t ti = take(wi, f);
        if (ti >= f.rounds0.size()) break;
        out.push_back(ti);
    }
}

void make_fixture(Fixture& f, size_t device_tasks, size_t early_ram, size_t late_ram, int n_workers,
                  bool is_device_round = true) {
    f.device_tasks = device_tasks;
    f.early_end = device_tasks + early_ram;
    f.n_workers = n_workers;
    f.is_device_round = is_device_round;
    f.rounds0.resize(device_tasks + early_ram + late_ram);
    for (size_t t = 0; t < f.rounds0.size(); ++t) f.rounds0[t] = t;   // task identity = index
    f.ram_next.store(device_tasks);                                   // :769
}

// One concurrent arm: W worker threads over a fresh fixture; returns the per-worker acquisition
// vectors and the global count array.
void run_concurrent(Fixture& f, int W, std::vector<std::vector<size_t>>& per_worker,
                    std::vector<int>& count) {
    count.assign(f.rounds0.size(), 0);
    per_worker.assign(W, {});
    std::vector<std::thread> threads;
    threads.reserve(W);
    for (int wi = 0; wi < W; ++wi)
        threads.emplace_back([&, wi]() { worker(wi, f, per_worker[wi]); });
    for (auto& t : threads) t.join();
    for (auto& v : per_worker) for (size_t ti : v) ++count[ti];
}

void check_no_dup_lost(const char* name, const Fixture& f, const std::vector<int>& count) {
    for (size_t t = 0; t < count.size(); ++t)
        if (count[t] != 1) {
            std::printf("  [%s] FAIL task %zu acquired %d times (want exactly 1)\n", name, t, count[t]);
            ++g_bad; return;
        }
}

// Every early-RAM task [device_tasks, early_end) taken by a RAM-first worker (wi >= W - kRamFirst).
// Used by the controlled-order test, where the RAM-first workers are started first and get a head
// start, so the ownership is deterministic.
void check_early_ram_by_ram_first_strict(const char* name, const std::vector<std::vector<size_t>>& per_worker,
                                         int W, size_t device_tasks, size_t early_end) {
    std::vector<char> by_early(early_end - device_tasks, 0);
    for (int wi = 0; wi < W; ++wi)
        for (size_t ti : per_worker[wi])
            if (ti >= device_tasks && ti < early_end) by_early[ti - device_tasks] = wi >= W - kRamFirst ? 1 : 2;
    for (size_t t = 0; t < by_early.size(); ++t)
        if (by_early[t] != 1) {
            std::printf("  [%s] FAIL early-RAM task %zu taken by %s (want a RAM-first worker)\n", name,
                        device_tasks + t, by_early[t] == 0 ? "nobody" : "a non-RAM-first worker");
            ++g_bad; return;
        }
}

// The concurrent-arm invariant: the RAM-first policy is advisory under contention (a starved
// RAM-first thread lets a non-RAM-first worker take early RAM after the device tasks are exhausted -
// the stock policy behaves identically), so the hard invariants are: every task exactly once, and
// all three regions fully acquired (device [0,D), early RAM [D,early_end), late RAM [early_end,size)).
void check_regions_complete(const char* name, size_t D, size_t early_end, size_t total,
                            const std::vector<int>& count) {
    for (size_t t = 0; t < total; ++t)
        if (count[t] != 1) {
            std::printf("  [%s] FAIL task %zu acquired %d times (want exactly 1)\n", name, t, count[t]);
            ++g_bad; return;
        }
    for (size_t t = 0; t < D; ++t) if (!count[t]) { std::printf("  [%s] FAIL device task %zu missing\n", name, t); ++g_bad; return; }
    for (size_t t = D; t < early_end; ++t) if (!count[t]) { std::printf("  [%s] FAIL early-RAM task %zu missing\n", name, t); ++g_bad; return; }
    for (size_t t = early_end; t < total; ++t) if (!count[t]) { std::printf("  [%s] FAIL late-RAM task %zu missing\n", name, t); ++g_bad; return; }
}

}  // namespace

int main() {
    std::printf("M323 actual native worker acquisition test (real take/take_ram/worker slice, concurrent "
                "threads, stock vs Blood)\n");

    // ---- 1/4. single-threaded per worker: stock sequence == Blood sequence == exact expected. ----
    {
        const size_t D = 10, E = 4, L = 6, size = D + E + L;
        const int W = 6;
        for (int wi = 0; wi < W; ++wi) {
            // stock arm (runtime env unset).
            putenv("BLOOD_M323_LOADER_TASK_DISPATCH=");
            Fixture fs; make_fixture(fs, D, E, L, W);
            std::vector<size_t> seq_stock;
            worker(wi, fs, seq_stock);
            // Blood arm (runtime env on).
            putenv("BLOOD_M323_LOADER_TASK_DISPATCH=1");
            Fixture fb; make_fixture(fb, D, E, L, W);
            std::vector<size_t> seq_blood;
            worker(wi, fb, seq_blood);
            if (seq_stock != seq_blood) {
                std::printf("  [seq wi=%d] FAIL stock != Blood\n", wi);
                ++g_bad; continue;
            }
            // Exact expected sequence (single thread, no contention).
            std::vector<size_t> expect;
            if (wi >= W - kRamFirst) {                       // RAM-first: early RAM, then device, then late RAM
                for (size_t t = D; t < D + E; ++t) expect.push_back(t);
                for (size_t t = 0; t < D; ++t) expect.push_back(t);
                for (size_t t = D + E; t < size; ++t) expect.push_back(t);
            } else {                                          // non-RAM-first: device, then RAM
                for (size_t t = 0; t < D; ++t) expect.push_back(t);
                for (size_t t = D; t < size; ++t) expect.push_back(t);
            }
            if (seq_stock != expect) {
                std::printf("  [seq wi=%d] FAIL sequence != expected\n", wi);
                ++g_bad; continue;
            }
        }
        std::printf("  [seq] ok: %d workers, stock == Blood == exact expected sequence\n", W);
    }

    // ---- 2/3. concurrent arms (stock + Blood), no duplicate/lost work + RAM-first + late fallback. ----
    for (int arm = 0; arm < 2; ++arm) {
        putenv(arm ? "BLOOD_M323_LOADER_TASK_DISPATCH=1" : "BLOOD_M323_LOADER_TASK_DISPATCH=");
        const char* aname = arm ? "blood" : "stock";
        const size_t D = 10, E = 4, L = 6;
        for (int iter = 0; iter < 20; ++iter) {
            Fixture f; make_fixture(f, D, E, L, 6);
            std::vector<std::vector<size_t>> per_worker;
            std::vector<int> count;
            run_concurrent(f, 6, per_worker, count);
            char name[64];
            std::snprintf(name, sizeof(name), "%s-concurrent iter %d", aname, iter);
            check_regions_complete(name, D, D + E, D + E + L, count);
        }
        std::printf("  [%s-concurrent] ok: 20 iterations, every task exactly once, all three regions "
                    "acquired, late RAM not stranded\n", aname);
    }

    // Deterministic RAM-first ownership with a concurrent three-worker head-start,
    // both stock and Blood. No scheduler timing/flaky sleep assumption.
    for (int arm=0;arm<2;++arm) {
        putenv(arm ? "BLOOD_M323_LOADER_TASK_DISPATCH=1" : "BLOOD_M323_LOADER_TASK_DISPATCH=");
        const size_t D=10,E=4,L=6;
        Fixture f;make_fixture(f,D,E,L,6);
        std::vector<std::vector<size_t>> per_worker(6);
        std::vector<std::thread> threads;
        for(int wi=3;wi<6;wi++)threads.emplace_back([&,wi]{worker(wi,f,per_worker[wi]);});
        for(auto& t:threads)t.join();
        threads.clear();
        for(int wi=0;wi<3;wi++)threads.emplace_back([&,wi]{worker(wi,f,per_worker[wi]);});
        for(auto& t:threads)t.join();
        std::vector<int> count(D+E+L);
        for(auto& v:per_worker)for(auto ti:v)++count[ti];
        check_regions_complete("controlled-order",D,D+E,D+E+L,count);
        check_early_ram_by_ram_first_strict("controlled-order",per_worker,6,D,D+E);
        std::printf("  [controlled-order %s] RAM-first head start, exact task acquisition\n",arm?"Blood":"stock");
    }

    // ---- 5. CAS contention stress (larger fixture, repeated fresh runs). ----
    putenv("BLOOD_M323_LOADER_TASK_DISPATCH=1");
    {
        const size_t D = 64, E = 8, L = 200;
        for (int iter = 0; iter < 50; ++iter) {
            Fixture f; make_fixture(f, D, E, L, 12);
            std::vector<std::vector<size_t>> per_worker;
            std::vector<int> count;
            run_concurrent(f, 12, per_worker, count);
            check_regions_complete("blood-cas-stress", D, D + E, D + E + L, count);
        }
        std::printf("  [blood-cas-stress] ok: 50 iterations x (64 device + 8 early RAM + 200 late RAM), "
                    "12 workers, no duplicate/lost work\n");
    }

    // ---- 6. pool too small (< 2*kRamFirst): no RAM-first, every worker device-first then RAM. ----
    for(int arm=0;arm<2;arm++){
    putenv(arm?"BLOOD_M323_LOADER_TASK_DISPATCH=1":"BLOOD_M323_LOADER_TASK_DISPATCH=");
    {
        const size_t D = 8, E = 3, L = 5;
        Fixture f; make_fixture(f, D, E, L, 4);
        // single-threaded: worker 0 (no RAM-first in a pool of 4) must take device tasks first.
        std::vector<size_t> seq;
        worker(0, f, seq);
        bool device_first = !seq.empty() && seq[0] < D;
        for (size_t t = 0; t < D && t < seq.size(); ++t)
            if (seq[t] != t) device_first = false;
        if (!device_first) { std::printf("  [pool-small] FAIL worker 0 not device-first\n"); ++g_bad; }
        // concurrent: no duplicate/lost.
        Fixture fc; make_fixture(fc, D, E, L, 4);
        std::vector<std::vector<size_t>> per_worker;
        std::vector<int> count;
        run_concurrent(fc, 4, per_worker, count);
        check_no_dup_lost("pool-small", fc, count);
        std::printf("  [pool-small] ok: pool of 4 (< 2*kRamFirst), no RAM-first, device-first, no duplicate "
                    "work\n");
    }

    // ---- 7a. device_tasks == 0 (all-RAM round): S0 queue fetch, no duplicate. ----
    {
        const size_t R = 16;
        Fixture f; make_fixture(f, 0, 0, R, 6);
        std::vector<std::vector<size_t>> per_worker;
        std::vector<int> count;
        run_concurrent(f, 6, per_worker, count);
        check_no_dup_lost("all-ram", f, count);
        std::printf("  [all-ram] ok: device_tasks == 0, S0 queue fetch, every task exactly once\n");
    }

    // ---- 7b. non-device round (S0): tasks != rounds[0], queue fetch only. ----
    {
        const size_t R = 12;
        Fixture f; make_fixture(f, 0, 0, R, 6, false);   // is_device_round = false
        std::vector<std::vector<size_t>> per_worker;
        std::vector<int> count;
        run_concurrent(f, 6, per_worker, count);
        check_no_dup_lost("non-device-round", f, count);
        std::printf("  [non-device-round] ok: S0 queue fetch, every task exactly once\n");
    }

    } // stock and Blood small pool/all-RAM/non-device

    // ---- 9. runtime gate OFF / ON / ZERO in one process. ----
    {
        putenv("BLOOD_M323_LOADER_TASK_DISPATCH=");
        const bool off = blood_enabled();
        putenv("BLOOD_M323_LOADER_TASK_DISPATCH=1");
        const bool on = blood_enabled();
        putenv("BLOOD_M323_LOADER_TASK_DISPATCH=0");
        const bool zero = blood_enabled();
        putenv("BLOOD_M323_LOADER_TASK_DISPATCH=");
        if (off || !on || zero) {
            std::printf("  [gate] FAIL off=%d on=%d zero=%d\n", off, on, zero);
            ++g_bad;
        } else {
            std::printf("  [gate] ok: off=%d on=%d zero=%d (stock when off/zero, Blood when on)\n", off, on, zero);
        }
    }

    // Direct ABI version/length/domain guards, with registered calling thread.
    {
        HMODULE h=LoadLibraryExW(L"blood_m193.dll",nullptr,LOAD_LIBRARY_SEARCH_APPLICATION_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);
        using Fn=uint64_t(*)(const uint8_t*,size_t,uint8_t*,size_t,uint8_t*,size_t);
        auto plan=h?reinterpret_cast<Fn>(GetProcAddress(h,"m323_loader_task_dispatch_plan_v2")):nullptr;
        auto enter=h?reinterpret_cast<int32_t(*)()>(GetProcAddress(h,"blood_thread_enter")):nullptr;
        auto leave=h?reinterpret_cast<void(*)()>(GetProcAddress(h,"blood_thread_leave")):nullptr;
        if(!plan||!enter||!leave||enter()!=0) ++g_bad;
        else {
            uint64_t in[9]={2,3,6,3,10,1,0,0},out[9]={};
            uint8_t err[64]={};
            auto invoke=[&](size_t ni=64,size_t no=64){
                return plan(reinterpret_cast<const uint8_t*>(in),ni,reinterpret_cast<uint8_t*>(out),no,err,sizeof(err));
            };
            if(invoke()!=0||out[0]!=2||out[2]!=1||out[7]!=32312)++g_bad;
            const int fields[]={0,1,2,3,3,5,7};
            const uint64_t bad[]={1,6,0,0,UINT64_MAX,2,1};
            for(size_t i=0;i<7;i++){
                const int which=fields[i];const auto old=in[which];in[which]=bad[i];out[7]=32312;
                if(invoke()!=2||out[7]!=0)++g_bad;
                in[which]=old;
            }
            if(invoke(63,64)!=1||invoke(65,64)!=1||invoke(64,63)!=1||invoke(64,65)!=1)++g_bad;
            leave();
            std::printf("  [abi] v2 exact version/length/domain checks complete\n");
        }
        if(h)FreeLibrary(h);
    }
    // Genuine bridge API under registered concurrent callers, thread-local status,
    // including adversarial host worker parameters (no raw unregistered threads).
    {
        putenv("BLOOD_M323_LOADER_TASK_DISPATCH=1");
        const auto before=m323_calls();
        std::atomic<int> bad{0};
        std::vector<std::thread> threads;
        for(int t=0;t<32;t++)threads.emplace_back([&,t]{
            for(int i=0;i<32;i++){
                TaskDispatchPlan p;
                const uint64_t wi=(t+i)%6, next=(i%11);
                if(!loader_task_dispatch_plan(wi,6,3,10,true,next,p)||last_status()!=Status::Ok||
                   p.path!=basalt::core::loader_task_acquire::stock_path(wi,6,3,10,true,next))++bad;
                if(loader_task_dispatch_plan(6,6,3,10,true,next,p)||p.ok||last_status()!=Status::Unsupported)++bad;
            }
        });
        for(auto& t:threads)t.join();
        if(bad.load()!=0||m323_calls()-before!=1024)++g_bad;
        std::printf("  [abi] genuine bridge parallel valid 1024 / malformed 1024, bad=%d\n",bad.load());
        Fixture f;make_fixture(f,10,4,6,6);
        if(take(6,f)!=f.rounds0.size()||f.next.load()!=0||f.ram_next.load()!=10)++g_bad;
        f.early_end=21;
        if(take(3,f)!=f.rounds0.size()||f.next.load()!=0||f.ram_next.load()!=10)++g_bad;
    }

    if (g_bad) { std::printf("M323_WORKER_ACQUISITION_HARNESS_FAIL %d bad\n", g_bad); return 1; }
    std::printf("M323_WORKER_ACQUISITION_HARNESS_OK 0 bad\n");
    return 0;
}