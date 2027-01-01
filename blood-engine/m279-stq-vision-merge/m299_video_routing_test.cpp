// M299: the Muse Glimmer video routing test. The Blood dll (m299_video.dll, bbm299v) window_order +
// sample_frames vs the reference C++ logic (src/models/museglimmer/vision/preprocess.cpp). Parity
// (the Blood output == the reference) for a spread of inputs + a concurrency dimension (multiple
// threads fire the Blood routing concurrently - the thread_local state must not cross frame indices
// / window orders).
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <algorithm>
#include <thread>
#include <atomic>

extern "C" {
int64_t m299v_window_order_c(int64_t gh, int64_t gw, int64_t window, int64_t order_ptr, int64_t order_cap, int64_t windows_ptr, int64_t windows_cap);
int64_t m299v_sample_frames_c(int64_t total, double src_fps, double fps, int64_t max_frames, int64_t temporal, int64_t idx_ptr, int64_t idx_cap);
int64_t m299v_windows_n();
}

// ---- the reference C++ logic (copied from src/models/museglimmer/vision/preprocess.cpp) ----
static void ref_window_order(int gh, int gw, int window, std::vector<int32_t>& order, std::vector<int>& windows) {
    order.clear(); windows.clear();
    const int nh = (gh + window - gh % window) / window, nw = (gw + window - gw % window) / window;
    for (int wy = 0; wy < nh; ++wy)
        for (int wx = 0; wx < nw; ++wx) {
            int count = 0;
            for (int y = wy * window; y < std::min(gh, (wy + 1) * window); ++y)
                for (int x = wx * window; x < std::min(gw, (wx + 1) * window); ++x) {
                    order.push_back(y * gw + x);
                    ++count;
                }
            if (count) windows.push_back(count);
        }
}
static std::vector<int64_t> ref_sample_frames(int64_t total, double src_fps, double fps, int max_frames, int temporal) {
    if (src_fps <= 0) src_fps = 24;
    int64_t n = std::min<int64_t>({(int64_t)(total * fps / src_fps), (int64_t)max_frames, total});
    n = std::max<int64_t>(temporal, n / temporal * temporal);
    n = std::min(n, total);
    std::vector<int64_t> idx;
    if (n <= 0) return idx;
    const double start = 0.0, end = (double)(total - 1);
    const double step = n > 1 ? (end - start) / (double)(n - 1) : 0.0;
    const int64_t half = n / 2;
    for (int64_t i = 0; i < n; ++i) {
        const double v = i < half ? start + step * (double)i : end - step * (double)(n - 1 - i);
        idx.push_back((int64_t)v);
    }
    return idx;
}

static std::atomic<int> fails{0};

static void test_window_order(int gh, int gw, int window) {
    std::vector<int32_t> ref_order; std::vector<int> ref_windows;
    ref_window_order(gh, gw, window, ref_order, ref_windows);
    std::vector<int32_t> bl_order(ref_order.size() + 16, 0);
    std::vector<int> bl_windows(ref_windows.size() + 16, 0);
    int64_t on = m299v_window_order_c(gh, gw, window, (int64_t)(uintptr_t)bl_order.data(), (int64_t)bl_order.size(),
                                      (int64_t)(uintptr_t)bl_windows.data(), (int64_t)bl_windows.size());
    int64_t wn = m299v_windows_n();
    if (on != (int64_t)ref_order.size()) { printf("FAIL window_order(%d,%d,%d) order n %lld != %zu\n", gh, gw, window, (long long)on, ref_order.size()); fails++; return; }
    if (wn != (int64_t)ref_windows.size()) { printf("FAIL window_order(%d,%d,%d) windows n %lld != %zu\n", gh, gw, window, (long long)wn, ref_windows.size()); fails++; return; }
    for (int64_t i = 0; i < on; i++) if (bl_order[i] != ref_order[i]) { printf("FAIL window_order(%d,%d,%d) order[%lld] %d != %d\n", gh, gw, window, (long long)i, bl_order[i], ref_order[i]); fails++; return; }
    for (int64_t i = 0; i < wn; i++) if (bl_windows[i] != ref_windows[i]) { printf("FAIL window_order(%d,%d,%d) windows[%lld] %d != %d\n", gh, gw, window, (long long)i, bl_windows[i], ref_windows[i]); fails++; return; }
}

static void test_sample_frames(int64_t total, double src_fps, double fps, int max_frames, int temporal) {
    auto ref = ref_sample_frames(total, src_fps, fps, max_frames, temporal);
    std::vector<int64_t> bl(ref.size() + 16, 0);
    int64_t n = m299v_sample_frames_c(total, src_fps, fps, max_frames, temporal, (int64_t)(uintptr_t)bl.data(), (int64_t)bl.size());
    if (n != (int64_t)ref.size()) { printf("FAIL sample_frames(%lld,%.1f,%.1f,%d,%d) n %lld != %zu\n", (long long)total, src_fps, fps, max_frames, temporal, (long long)n, ref.size()); fails++; return; }
    for (int64_t i = 0; i < n; i++) if (bl[i] != ref[i]) { printf("FAIL sample_frames(%lld,%.1f,%.1f,%d,%d) idx[%lld] %lld != %lld\n", (long long)total, src_fps, fps, max_frames, temporal, (long long)i, (long long)bl[i], (long long)ref[i]); fails++; return; }
}

int main() {
    // window_order parity (a spread of grid/window sizes, incl. non-multiples -> the extra window pad)
    test_window_order(8, 8, 4);
    test_window_order(16, 12, 8);
    test_window_order(5, 7, 3);
    test_window_order(32, 32, 16);
    test_window_order(10, 10, 32);   // window > grid -> one padded window
    test_window_order(1, 1, 4);
    // sample_frames parity (a spread of total/fps/max_frames/temporal, incl. src_fps<=0 -> 24)
    test_sample_frames(300, 30.0, 2.0, 600, 2);
    test_sample_frames(100, 24.0, 1.0, 60, 2);
    test_sample_frames(50, 0.0, 2.0, 600, 4);
    test_sample_frames(1000, 30.0, 1.0, 600, 2);
    test_sample_frames(10, 24.0, 100.0, 600, 2);   // n capped by total
    test_sample_frames(1, 24.0, 1.0, 600, 2);      // n <= 1
    test_sample_frames(64, 24.0, 0.5, 8, 4);       // n capped by max_frames

    // concurrency: 4 threads fire the Blood routing concurrently (the thread_local state must not
    // cross). Each thread runs its own (gh,gw,window) + (total,...) and checks its own result.
    struct Spec { int gh, gw, window; int64_t total; double src_fps, fps; int max_frames, temporal; };
    Spec specs[4] = {
        {8, 8, 4, 300, 30.0, 2.0, 600, 2},
        {16, 12, 8, 100, 24.0, 1.0, 60, 2},
        {5, 7, 3, 50, 0.0, 2.0, 600, 4},
        {32, 32, 16, 1000, 30.0, 1.0, 600, 2},
    };
    std::atomic<int> cfails{0};
    std::vector<std::thread> ths;
    for (int t = 0; t < 4; t++) {
        ths.emplace_back([&, t]() {
            Spec s = specs[t];
            for (int r = 0; r < 200; r++) {
                // window_order
                std::vector<int32_t> ref_order; std::vector<int> ref_windows;
                ref_window_order(s.gh, s.gw, s.window, ref_order, ref_windows);
                std::vector<int32_t> bl_order(ref_order.size() + 16, 0);
                std::vector<int> bl_windows(ref_windows.size() + 16, 0);
                int64_t on = m299v_window_order_c(s.gh, s.gw, s.window, (int64_t)(uintptr_t)bl_order.data(), (int64_t)bl_order.size(),
                                                  (int64_t)(uintptr_t)bl_windows.data(), (int64_t)bl_windows.size());
                if (on != (int64_t)ref_order.size()) { cfails++; return; }
                for (int64_t i = 0; i < on; i++) if (bl_order[i] != ref_order[i]) { cfails++; return; }
                // sample_frames
                auto ref = ref_sample_frames(s.total, s.src_fps, s.fps, s.max_frames, s.temporal);
                std::vector<int64_t> bl(ref.size() + 16, 0);
                int64_t n = m299v_sample_frames_c(s.total, s.src_fps, s.fps, s.max_frames, s.temporal, (int64_t)(uintptr_t)bl.data(), (int64_t)bl.size());
                if (n != (int64_t)ref.size()) { cfails++; return; }
                for (int64_t i = 0; i < n; i++) if (bl[i] != ref[i]) { cfails++; return; }
            }
        });
    }
    for (auto& th : ths) th.join();
    fails += cfails;
    printf("%s (parity + 4-thread x 200-round concurrency, fails=%d)\n", fails ? "M299 video routing: FAIL" : "M299 video routing: PASS", fails.load());
    return fails ? 1 : 0;
}