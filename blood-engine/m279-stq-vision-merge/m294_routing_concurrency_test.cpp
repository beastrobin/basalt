// M299: the M294 m150 routing CONCURRENCY host trace. Four threads fire the Blood vision input
// routing (m294_m150_run_c) concurrently with MIXED image sizes, multiple rounds, + a cancel round
// (thread 2 round 2 submits a slot then cancels before geometry/preprocess). Verifies the
// thread-local scratch + the mutex-guarded slot/seq storage: no cross-image (each slot's geometry/
// preprocess uses its OWN image's w/h/rgb - the canvas aspect matches its own image), no buffer
// overrun (the patches are all finite, no NaN from a cross-thread scratch), the slot count correct.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>
#include <fstream>
#include <atomic>
#include <string>

extern "C" {
int64_t m294_open(int64_t, int64_t);
int64_t m294_m150_run_c(int64_t cmd, int64_t h, int64_t slot, int64_t a, int64_t b, int64_t c);
int64_t m294_image_count(int64_t h);
}

static std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

struct Img { std::string path; int w, h; };

int main(int argc, char** argv) {
    std::string dir = (argc > 1) ? argv[1] : ".";
    Img imgs[4] = {
        {dir + "/fix64x48.png", 64, 48},
        {dir + "/fix96x64.png", 96, 64},
        {dir + "/fix32x32.png", 32, 32},
        {dir + "/fix128x96.png", 128, 96},
    };
    int64_t h = m294_open(64, 8388608);
    if (h <= 0) { printf("FAIL m294_open\n"); return 1; }
    const int ROUNDS = 5;
    std::atomic<int> fails{0};
    std::atomic<int> cancels{0};
    std::vector<std::thread> ths;
    for (int i = 0; i < 4; i++) {
        ths.emplace_back([&, i]() {
            auto data = read_file(imgs[i].path);
            if (data.empty()) { printf("FAIL read %s\n", imgs[i].path.c_str()); fails++; return; }
            for (int r = 0; r < ROUNDS; r++) {
                uint64_t slot_u = 0;
                if (m294_m150_run_c(0, h, 0, (int64_t)data.data(), (int64_t)data.size(), (int64_t)(uintptr_t)&slot_u) != 0) {
                    printf("FAIL slot%d round%d submit\n", i, r); fails++; return;
                }
                int64_t slot = (int64_t)slot_u;
                // the cancel round: round 2, thread 2 submits a slot then cancels (client cancel
                // before geometry/preprocess). The slot is still pushed; the other threads continue.
                if (r == 2 && i == 2) { cancels++; continue; }
                uint64_t geo4[4] = {0, 0, 0, 0};
                if (m294_m150_run_c(2, h, slot, (int64_t)(uintptr_t)geo4, 0, 0) != 0) {
                    printf("FAIL slot%d round%d geometry\n", i, r); fails++; return;
                }
                int64_t cw = (int64_t)geo4[0], ch = (int64_t)geo4[1], np = (int64_t)geo4[3];
                // the canvas must be a multiple of 32 (patch 16 * merge 2)
                if (cw % 32 != 0 || ch % 32 != 0) {
                    printf("FAIL slot%d round%d canvas %lldx%lld not mult 32\n", i, r, (long long)cw, (long long)ch); fails++; return;
                }
                // the merged-token count in [min_tokens 64, max_tokens 4096]
                int64_t mt = (cw / 32) * (ch / 32);
                if (mt < 64 || mt > 4096) {
                    printf("FAIL slot%d round%d merged_tokens %lld out of [64,4096]\n", i, r, (long long)mt); fails++; return;
                }
                // CROSS-IMAGE check: the canvas aspect must match THIS thread's image aspect (the
                // slot's geometry used its own image's w/h, not another thread's)
                double img_ar = (double)imgs[i].w / imgs[i].h;
                double cv_ar = (double)cw / ch;
                if (cv_ar < img_ar / 1.5 || cv_ar > img_ar * 1.5) {
                    printf("FAIL slot%d round%d canvas %lldx%lld ar %.2f vs img %dx%d ar %.2f (CROSS-IMAGE)\n",
                           i, r, (long long)cw, (long long)ch, cv_ar, imgs[i].w, imgs[i].h, img_ar); fails++; return;
                }
                // the patch count must match the canvas
                int64_t exp_np = (cw / 16) * (ch / 16);
                if (np != exp_np) { printf("FAIL slot%d round%d np %lld != %lld\n", i, r, (long long)np, (long long)exp_np); fails++; return; }
                std::vector<float> patches((size_t)np * 768);
                int64_t got = m294_m150_run_c(3, h, slot, (int64_t)(uintptr_t)patches.data(), (int64_t)patches.size(), 0);
                if (got != (int64_t)patches.size()) {
                    printf("FAIL slot%d round%d preprocess got %lld != %lld\n", i, r, (long long)got, (long long)patches.size()); fails++; return;
                }
                // the patches must be all finite (no NaN from a cross-thread scratch overrun)
                for (float v : patches) if (v != v) { printf("FAIL slot%d round%d NaN patch\n", i, r); fails++; return; }
                if (r == 0) printf("slot%d %dx%d -> canvas %lldx%lld mt=%lld np=%lld\n", i, imgs[i].w, imgs[i].h, (long long)cw, (long long)ch, (long long)mt, (long long)np);
            }
        });
    }
    for (auto& t : ths) t.join();
    // the slot count: 4 threads * 5 rounds = 20 submits (the cancel round still pushes a slot)
    int64_t n = m294_image_count(h);
    printf("slots=%lld (expect 20) cancels=%d fails=%d\n", (long long)n, cancels.load(), fails.load());
    if (n != 20) { printf("FAIL slot count %lld != 20\n", (long long)n); fails++; }
    if (cancels.load() != 1) { printf("FAIL cancels %d != 1\n", cancels.load()); fails++; }
    printf("%s\n", fails.load() ? "M299 routing concurrency: FAIL" : "M299 routing concurrency: PASS");
    return fails.load() ? 1 : 0;
}