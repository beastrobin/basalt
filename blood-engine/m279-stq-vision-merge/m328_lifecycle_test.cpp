// M328: the Blood-owned per-request media handle lifecycle / slot-budget / alignment-record host
// trace. Verifies the actual consumed state the M294 routing + the M263 pipeline now own:
//   - handle_reset clears the per-request image slots + the alignment record but KEEPS the budget;
//   - set_budget resizes the per-request slot budget (the request's image/frame count) and the
//     Blood-side cmd 0 enforcement names the overflow (rc 10) at the budget;
//   - the alignment record (one -(slot+1) per submit, in submit order) reads back via cmd 5 and
//     matches the submitted slots;
//   - close frees the live registry entry; a reopened ID is distinct, and a
//     stale operation cannot affect a replacement request;
//   - malformed budget args are refused (the same 1..256 / >=1024 validation as m294_open).
// Runs on the real fresh m294_m150 routing (the Blood dispatch behind m294_m150_run_c) on tiny
// synthetic in-memory BMPs - no model, no GPU, no real inference.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <fstream>
#include <string>
#include "media_fixture.hpp"

extern "C" {
int64_t m294_open(int64_t, int64_t);
int m294_close(int64_t);
int64_t m294_handle_reset(int64_t);
int m294_set_budget(int64_t, int64_t, int64_t);
int64_t m294_max_images(int64_t);
int64_t m294_max_image_bytes(int64_t);
int64_t m294_image_count(int64_t);
int64_t m294_seq_count(int64_t);
int64_t m294_seq_get(int64_t, int64_t*, int64_t);
int64_t m294_m150_run_c(int64_t cmd, int64_t h, int64_t slot, int64_t a, int64_t b, int64_t c);
int64_t m294_decode_image(const uint8_t*, int64_t);
int m294_slot_push(int64_t,int64_t,int64_t,int64_t,const uint8_t*,int64_t);
}

static int fails = 0;
static void ck(const char* name, bool ok, const char* detail = nullptr) {
    printf("  %s %s%s%s\n", ok ? "ok  " : "FAIL", name, detail ? ": " : "", detail ? detail : "");
    if (!ok) fails++;
}

int main() {
    auto img=media_fixture(64,48);
    auto tiny=media_fixture(8,8);

    // --- open + submit 3 + the alignment record ---
    int64_t h = m294_open(8, 8388608);
    ck("m294_open(8)", h > 0);
    for (int i = 0; i < 3; i++) {
        uint64_t slot_u = 0;
        int64_t rc = m294_m150_run_c(0, h, 0, (int64_t)img.data(), (int64_t)img.size(), (int64_t)(uintptr_t)&slot_u);
        if (rc != 0) { printf("FAIL submit %d rc %lld\n", i, (long long)rc); fails++; }
    }
    ck("image_count==3 after 3 submits", m294_image_count(h) == 3, nullptr);
    ck("seq_count==3 after 3 submits", m294_seq_count(h) == 3, nullptr);
    // the alignment record: one -(slot+1) per submit, slots 0,1,2 in order -> -1,-2,-3
    int64_t seq[8] = {0};
    int64_t got = m294_seq_get(h, seq, 8);
    ck("seq_get count==3", got == 3, nullptr);
    ck("alignment record == [-1,-2,-3]", got == 3 && seq[0] == -1 && seq[1] == -2 && seq[2] == -3, nullptr);

    // --- handle_reset: clear slots + seq, KEEP the budget ---
    int64_t rr = m294_handle_reset(h);
    ck("handle_reset rc==0", rr == 0, nullptr);
    ck("image_count==0 after reset", m294_image_count(h) == 0, nullptr);
    ck("seq_count==0 after reset", m294_seq_count(h) == 0, nullptr);
    ck("budget kept after reset (max_images==8)", m294_max_images(h) == 8, nullptr);
    // resubmit after reset works (the slots were cleared)
    uint64_t slot_u = 0;
    ck("submit after reset ok", m294_m150_run_c(0, h, 0, (int64_t)img.data(), (int64_t)img.size(), (int64_t)(uintptr_t)&slot_u) == 0, nullptr);
    ck("image_count==1 after reset+resubmit", m294_image_count(h) == 1, nullptr);

    // --- set_budget: resize the per-request budget + the Blood-side cmd 0 enforcement ---
    m294_handle_reset(h);
    int64_t sb = m294_set_budget(h, 5, 8388608);
    ck("set_budget(5) rc==0", sb == 0, nullptr);
    ck("max_images==5 after set_budget", m294_max_images(h) == 5, nullptr);
    ck("max_image_bytes==8388608 after set_budget", m294_max_image_bytes(h) == 8388608, nullptr);
    // submit 5 (the budget), the 6th must name the overflow (rc 10, the Blood-side check)
    int submit_rc = 0;
    for (int i = 0; i < 5; i++) {
        uint64_t su = 0;
        submit_rc = (int)m294_m150_run_c(0, h, 0, (int64_t)img.data(), (int64_t)img.size(), (int64_t)(uintptr_t)&su);
        if (submit_rc != 0) { printf("FAIL budget submit %d rc %d\n", i, submit_rc); fails++; }
    }
    ck("5 submits within budget ok", submit_rc == 0 && m294_image_count(h) == 5, nullptr);
    uint64_t su6 = 0;
    int64_t rc6 = m294_m150_run_c(0, h, 0, (int64_t)img.data(), (int64_t)img.size(), (int64_t)(uintptr_t)&su6);
    ck("6th submit over budget -> rc 10 (named)", rc6 == 10, nullptr);

    // --- budget_query (cmd 8) round-trip ---
    int64_t bq[2] = {0, 0};
    m294_m150_run_c(8, h, 0, (int64_t)(uintptr_t)bq, 0, 0);
    ck("cmd 8 budget_query == [5, 8388608]", bq[0] == 5 && bq[1] == 8388608, nullptr);

    // --- malformed budget args refused (the m294_open validation) ---
    ck("set_budget max_images=0 -> rc 1", m294_set_budget(h, 0, 8388608) == 1, nullptr);
    ck("set_budget max_images=257 -> rc 1 (>256)", m294_set_budget(h, 257, 8388608) == 1, nullptr);
    ck("set_budget max_image_bytes=512 -> rc 1 (<1024)", m294_set_budget(h, 8, 512) == 1, nullptr);
    ck("set_budget valid (256, 1024) -> rc 0", m294_set_budget(h, 256, 1024) == 0, nullptr);

    // --- close erases the live handle + reopen has a distinct ID ---
    ck("reset before byte test",m294_handle_reset(h)==0);
    ck("tiny image fits 1024",m294_m150_run_c(0,h,0,(int64_t)tiny.data(),(int64_t)tiny.size(),(int64_t)&su6)==0);
    ck("valid oversized image refused predecode rc11",m294_m150_run_c(0,h,0,(int64_t)img.data(),(int64_t)img.size(),(int64_t)&su6)==11);
    std::vector<uint8_t> oversized_bad(1025,0);
    ck("malformed oversized refused by byte budget before decode",m294_m150_run_c(0,h,0,(int64_t)oversized_bad.data(),(int64_t)oversized_bad.size(),(int64_t)&su6)==11);
    ck("malformed in budget refused",m294_m150_run_c(0,h,0,(int64_t)oversized_bad.data(),16,(int64_t)&su6)!=0);
    ck("no image or alignment mutation on refusal",m294_image_count(h)==1&&m294_seq_count(h)==1);
    ck("raw decode for backstop",m294_decode_image(img.data(),img.size())==64*48*3);
    ck("locked final byte backstop",m294_slot_push(h,3,64,48,img.data(),img.size())==11&&m294_image_count(h)==1);
    ck("negative seq length refused",m294_seq_get(h,seq,-1)==-1);
    ck("invalid slot refuses and leaves output",m294_m150_run_c(1,h,100,(int64_t)bq,0,0)==-1&&bq[0]==5);
    m294_set_budget(h, 8, 8388608);
    int64_t cr = m294_close(h);
    ck("close rc==0", cr == 0, nullptr);
    int64_t h2 = m294_open(8, 8388608);
    ck("reopen distinct live ID",h2>0&&h2!=h);
    ck("closed handle not revivable",m294_set_budget(h,8,8388608)==1&&m294_handle_reset(h)==1&&m294_image_count(h)==-1);
    ck("old close cannot close replacement",m294_close(h)==1&&m294_image_count(h2)==0);
    ck("closed submit and query refuse",m294_m150_run_c(0,h,0,(int64_t)tiny.data(),(int64_t)tiny.size(),(int64_t)&su6)==-1&&m294_m150_run_c(8,h,0,(int64_t)bq,0,0)==-1);
    ck("closed readback refuses",m294_seq_get(h,seq,8)==-1);
    ck("reopened handle has cleared slots", m294_image_count(h2) == 0, nullptr);
    ck("reopened handle budget==8", m294_max_images(h2) == 8, nullptr);
    uint64_t su2 = 0;
    ck("submit on reopened handle ok", m294_m150_run_c(0, h2, 0, (int64_t)img.data(), (int64_t)img.size(), (int64_t)(uintptr_t)&su2) == 0, nullptr);
    ck("reopened handle image_count==1", m294_image_count(h2) == 1, nullptr);
    m294_close(h2);

    printf("%s\n", fails ? "M328 lifecycle: FAIL" : "M328 lifecycle: PASS");
    return fails ? 1 : 0;
}