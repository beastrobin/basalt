// src/core/m213_blood_task.cpp - the M213 task-planning bridge. stock_task_plan is the stock C++
// planning Loader::run always did (the staging mirror, the piece split, the card-ordered stable
// sort, the ready ownership and the two rounds); blood_task_plan runs the pure Blood m213_task_plan
// export over the same inputs. Both produce a BloodTaskPlan the stock Loader::run consumes (mapping
// it back to its Task / remaining / mirror). A missing DLL under opt-in is fatal (fail closed).
#include "basalt/core/m213_blood_task.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <map>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

using basalt::core::Conv;
using basalt::core::LoadItem;
using basalt::core::conv_out_bytes;

namespace {
const uint64_t M213_ITEM_SZ = 104;
const uint64_t M213_TASK_SZ = 24;
const uint64_t M213_U64MAX = ~0ull;

void wr_u64(uint8_t* b, size_t off, uint64_t v) { memcpy(b + off, &v, 8); }
uint64_t rd_u64(const uint8_t* b, size_t off) { uint64_t v = 0; memcpy(&v, b + off, 8); return v; }
int64_t rd_i64(const uint8_t* b, size_t off) { int64_t v = 0; memcpy(&v, b + off, 8); return v; }

void pack_item(uint8_t* r, const LoadItem& it) {
    wr_u64(r, 0, (uint64_t) it.file);
    wr_u64(r, 8, it.off);
    wr_u64(r, 16, it.bytes);
    wr_u64(r, 24, (uint64_t) (uintptr_t) it.from);
    wr_u64(r, 32, (uint64_t) it.from_device);
    wr_u64(r, 40, (uint64_t) (uintptr_t) it.host);
    wr_u64(r, 48, (uint64_t) (uintptr_t) it.dev);
    wr_u64(r, 56, (uint64_t) it.device);
    wr_u64(r, 64, (uint64_t) it.conv);
    wr_u64(r, 72, it.count);
    wr_u64(r, 80, (uint64_t) (uintptr_t) it.part);
    wr_u64(r, 88, (uint64_t) (uintptr_t) it.span.get());
    wr_u64(r, 96, (uint64_t) (uintptr_t) it.ready.get());
}

std::atomic<uint64_t> g_blood_calls{0}, g_stock_calls{0};
#ifdef _WIN32
typedef uint64_t (*M213Fn)(const uint8_t*, size_t, uint8_t*, size_t, uint8_t*, size_t);
M213Fn g_m213 = nullptr;
bool g_m213_tried = false;
bool m213_load(std::string& err) {
    if (g_m213 != nullptr) return true;
    if (g_m213_tried) { err = "blood_m193.dll failed to load earlier"; return false; }
    g_m213_tried = true;
    HMODULE h = LoadLibraryA("blood_m193.dll");
    if (h == nullptr) { err = "BLOOD_M213_TASK_PLAN=1 but blood_m193.dll did not load"; return false; }
    g_m213 = (M213Fn) GetProcAddress(h, "m213_task_plan");
    if (g_m213 == nullptr) { err = "blood_m193.dll is missing m213_task_plan"; return false; }
    return true;
}
#endif
}  // namespace

namespace basalt::core::m213 {

bool blood_task_enabled() {
    const char* e = std::getenv("BLOOD_M213_TASK_PLAN");
    return e != nullptr && std::string(e) == "1";
}
uint64_t blood_call_count() { return g_blood_calls.load(std::memory_order_relaxed); }
uint64_t stock_call_count() { return g_stock_calls.load(std::memory_order_relaxed); }

void stock_task_plan(const std::vector<LoadItem>& items, int main_card, uint64_t kchunk,
                     uint64_t kalign, uint64_t threads, BloodTaskPlan& out) {
    g_stock_calls.fetch_add(1, std::memory_order_relaxed);
    out = BloodTaskPlan{};
    out.mirror.assign(items.size(), MirrorFlat{nullptr, 0});
    // the staging mirror: a host range that is a run of whole device reads shares their staging.
    const bool has_host = std::any_of(items.begin(), items.end(),
                                      [](const LoadItem& it) { return it.host && !it.from; });
    if (has_host) {
        std::map<std::pair<int, uint64_t>, size_t> gpu;
        std::vector<size_t> run;
        for (size_t i = 0; i < items.size(); ++i) {
            const LoadItem& it = items[i];
            if (it.from || it.from_device >= 0 || it.conv != Conv::Copy || it.bytes == 0 ||
                it.off > M213_U64MAX - it.bytes)
                continue;
            if (it.dev) { gpu[{it.file, it.off}] = i; continue; }
            if (it.count != it.bytes || it.span) continue;
            run.clear();
            uint64_t offset = 0;
            while (offset < it.bytes) {
                auto found = gpu.find({it.file, it.off + offset});
                if (found == gpu.end() || out.mirror[found->second].dst) break;
                const uint64_t n = items[found->second].bytes;
                if (n > it.bytes - offset) break;
                run.push_back(found->second);
                offset += n;
            }
            if (offset != it.bytes) continue;
            out.mirror[i] = MirrorFlat{(uint8_t*) (uintptr_t) it.host, i};
            for (size_t j : run)
                out.mirror[j] = MirrorFlat{(uint8_t*) (uintptr_t) (it.host + (items[j].off - it.off)), i};
        }
    }
    // the last card read; the piece split into the two rounds + the host reads.
    out.last_card_item = 0;
    for (size_t i = 0; i < items.size(); ++i)
        if (items[i].from == nullptr && items[i].dev != nullptr) out.last_card_item = i;
    std::vector<TaskFlat> host_reads;
    std::map<uint64_t, uint64_t> ready_count;
    for (size_t i = 0; i < items.size(); ++i) {
        const LoadItem& it = items[i];
        if (it.host && out.mirror[i].dst) continue;   // its device tasks place this range
        const uint64_t step = it.conv == Conv::Copy ? kchunk : kchunk / 4;
        const bool from_file = it.from == nullptr;
        const bool has_ready = it.ready && from_file && it.host;
        if (from_file && it.dev != nullptr) out.device_bytes += it.bytes;
        std::vector<TaskFlat>& tasks = !from_file ? out.round1 : it.dev != nullptr ? out.round0 : host_reads;
        for (uint64_t off = 0; off < it.bytes; off += step) {
            const uint64_t len = std::min(step, it.bytes - off);
            tasks.push_back(TaskFlat{(uint32_t) i, off, len});
            if (has_ready) ready_count[(uint64_t) (uintptr_t) it.ready.get()]++;
            if (&tasks == &host_reads && i < out.last_card_item) out.early_ram = host_reads.size();
            out.piece = std::max(out.piece, len);
            if (it.conv != Conv::Copy) out.out_piece = std::max(out.out_piece, conv_out_bytes(it.conv, len));
        }
    }
    // the card ordering: a stable sort of the device reads by card rank (the main card first, then
    // the others by ordinal; plan order within a card).
    const auto card_rank = [&](int d) { return d == main_card ? -1 : d; };
    std::stable_sort(out.round0.begin(), out.round0.end(), [&](const TaskFlat& a, const TaskFlat& b) {
        return card_rank(items[a.item].device) < card_rank(items[b.item].device);
    });
    out.device_tasks = out.round0.size();
    out.round0.insert(out.round0.end(), host_reads.begin(), host_reads.end());
    out.n_workers = std::min(threads, std::max(out.round0.size(), out.round1.size()));
    for (auto& kv : ready_count) out.ready.push_back({kv.first, kv.second});
}

bool blood_task_plan(const std::vector<LoadItem>& items, int main_card, uint64_t kchunk,
                     uint64_t kalign, uint64_t threads, uint64_t n_files, BloodTaskPlan& out,
                     std::string& err) {
#ifdef _WIN32
    if (!m213_load(err)) return false;
    const size_t in_sz = 48 + items.size() * M213_ITEM_SZ;
    std::vector<uint8_t> in(in_sz, 0);
    wr_u64(in.data(), 0, items.size());
    wr_u64(in.data(), 8, (uint64_t) main_card);
    wr_u64(in.data(), 16, kchunk);
    wr_u64(in.data(), 24, kalign);
    wr_u64(in.data(), 32, threads);
    wr_u64(in.data(), 40, n_files);
    for (size_t i = 0; i < items.size(); ++i) pack_item(in.data() + 48 + i * M213_ITEM_SZ, items[i]);

    // the task buffer: each item splits into bytes/step pieces (step >= kchunk/4 for a converted
    // range), so the total task count is bounded by total_bytes / (kchunk/4); size generously.
    uint64_t total_bytes = 0;
    for (const auto& it : items) total_bytes += it.bytes;
    const uint64_t step_min = kchunk / 4 > 0 ? kchunk / 4 : 1;
    const uint64_t max_pieces = total_bytes / step_min + items.size() + 16;
    const size_t out_sz = 80 + (size_t) (max_pieces * M213_TASK_SZ) + 16 * (items.size() + 1) +
                         items.size() * 16 + 64;
    std::vector<uint8_t> outbuf(out_sz, 0);
    std::vector<uint8_t> errbuf(512, 0);
    g_blood_calls.fetch_add(1, std::memory_order_relaxed);
    const uint64_t rc = g_m213(in.data(), in.size(), outbuf.data(), outbuf.size(), errbuf.data(),
                               errbuf.size());
    if (rc != 0) {
        err = std::string((char*) errbuf.data());
        if (err.empty()) err = "Blood task plan failed";
        return false;
    }
    out = BloodTaskPlan{};
    const uint64_t n_round0 = rd_u64(outbuf.data(), 0);
    const uint64_t n_round1 = rd_u64(outbuf.data(), 8);
    out.piece = rd_u64(outbuf.data(), 16);
    out.out_piece = rd_u64(outbuf.data(), 24);
    out.device_bytes = rd_u64(outbuf.data(), 32);
    out.early_ram = rd_u64(outbuf.data(), 40);
    out.last_card_item = rd_u64(outbuf.data(), 48);
    out.n_workers = rd_u64(outbuf.data(), 56);
    out.device_tasks = rd_u64(outbuf.data(), 64);
    const uint64_t n_ready = rd_u64(outbuf.data(), 72);
    uint64_t p = 80;
    out.round0.reserve(n_round0);
    for (uint64_t i = 0; i < n_round0; ++i) {
        out.round0.push_back(TaskFlat{(uint32_t) rd_u64(outbuf.data(), p), rd_u64(outbuf.data(), p + 8),
                                      rd_u64(outbuf.data(), p + 16)});
        p += M213_TASK_SZ;
    }
    out.round1.reserve(n_round1);
    for (uint64_t i = 0; i < n_round1; ++i) {
        out.round1.push_back(TaskFlat{(uint32_t) rd_u64(outbuf.data(), p), rd_u64(outbuf.data(), p + 8),
                                      rd_u64(outbuf.data(), p + 16)});
        p += M213_TASK_SZ;
    }
    out.ready.reserve(n_ready);
    for (uint64_t i = 0; i < n_ready; ++i) {
        out.ready.push_back({rd_u64(outbuf.data(), p), rd_u64(outbuf.data(), p + 8)});
        p += 16;
    }
    out.mirror.assign(items.size(), MirrorFlat{nullptr, 0});
    for (size_t i = 0; i < items.size(); ++i) {
        out.mirror[i] = MirrorFlat{(uint8_t*) (uintptr_t) rd_u64(outbuf.data(), p), rd_u64(outbuf.data(), p + 8)};
        p += 16;
    }
    return true;
#else
    (void) items; (void) main_card; (void) kchunk; (void) kalign; (void) threads; (void) n_files;
    err = "BLOOD_M213_TASK_PLAN=1 but this build has no blood_m193.dll";
    return false;
#endif
}

}  // namespace basalt::core::m213