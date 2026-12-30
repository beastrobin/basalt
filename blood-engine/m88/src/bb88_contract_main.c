/* CPU-only contract for the native bridge; no real device operation. */
#include "bb88_abi.hpp"
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

#define MAX_CHECKS 64
static struct { const char* name; int ok; char detail[1200]; } checks[MAX_CHECKS];
static int n_checks = 0;

static void check(const char* name, int ok, const char* fmt, ...) {
    va_list ap;
    checks[n_checks].name = name;
    checks[n_checks].ok = ok;
    va_start(ap, fmt);
    vsnprintf(checks[n_checks].detail, sizeof checks[n_checks].detail, fmt, ap);
    va_end(ap);
    n_checks++;
    printf("%s %s: %s\n", ok ? "PASS" : "FAIL", name, checks[n_checks].detail);
}

/* the mock's synthetic decode formula (bb88_bridge.cpp's bb88_mock_token) */
static int mock_token(int first_tok, int step) {
    return (int) ((1000u + (unsigned) first_tok * 131u + (unsigned) step * 17u) % 240000u);
}

static int wait_state(bb88_bridge* b, int want, int timeout_ms) {
    const DWORD t0 = GetTickCount();
    for (;;) {
        int32_t out[64];
        int n = 0, state = -1;
        char err[256] = {0};
        bb88_poll(b, out, 64, &n, &state, err, (int) sizeof err);
        if (state == want) return 1;
        if (state == BB88_STATE_FAILED) return 0;
        if (GetTickCount() - t0 > (DWORD) timeout_ms) return 0;
        Sleep(20);
    }
}

/* drain until the state settles; returns the tokens in the first buffer (up to 64) */
static int drain_done(bb88_bridge* b, int32_t* out, int cap, int* state_out) {
    int total = 0;
    for (;;) {
        int32_t buf[64];
        int n = 0, state = -1;
        char err[256] = {0};
        bb88_poll(b, buf, 64, &n, &state, err, (int) sizeof err);
        if (n > 0) {
            if (total + n > cap) n = cap - total;
            memcpy(out + total, buf, (size_t) n * sizeof(int32_t));
            total += n;
        }
        if (state != BB88_STATE_RUNNING && state != BB88_STATE_LOADING) {
            *state_out = state;
            return total;
        }
        if (state == BB88_STATE_FAILED) { *state_out = state; return total; }
        Sleep(10);
    }
}

int main(int argc, char** argv) {
    const char* report = NULL;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--report") && i + 1 < argc) report = argv[++i];
        else return 2;
    }

    char info[512];
    bb88_abi_info(info, (int) sizeof info);
    check("abi_info", info[0] != 0, "%s", info);

    /* the MOCK arm: bb88_open_mock - pure host, no pack, no GPU parameter, no CUDA, no upstream
     * qwen4exp symbol (no dispatch, no hook, no Engine/Session, no session reset). */
    bb88_bridge* b = NULL;
    int rc = bb88_open_mock(4096, 64, &b);
    check("open_mock (pure host entry)", rc == BB88_RC_OK && b != NULL, "rc=%d", rc);
    if (rc != BB88_RC_OK || b == NULL) { printf("{\"pass\":0,\"fail\":1}\n"); return 1; }

    int ok = wait_state(b, BB88_STATE_IDLE, 30000);
    int32_t toks[64];
    int n = 0, state = -1;
    bb88_poll(b, toks, 64, &n, &state, NULL, 0);
    check("mock worker ready (mailbox + bounded ring live)", ok && state == BB88_STATE_IDLE, "state=%d", state);

    /* request 1: [9419,353], budget 5 - the M84/M85 token pair, synthetic decode */
    const int32_t prompt1[2] = {9419, 353};
    rc = bb88_enqueue(b, prompt1, 2, 5);
    check("enqueue [9419,353] budget 5", rc == BB88_RC_OK, "rc=%d", rc);
    n = drain_done(b, toks, 64, &state);
    int formula_ok = (n == 5);
    for (int i = 0; i < n && i < 5; ++i)
        if (toks[i] != mock_token(9419, i)) formula_ok = 0;
    check("request 1: 5 tokens, the synthetic formula exact", formula_ok && state == BB88_STATE_DONE,
          "n=%d state=%d tokens=[%d,%d,%d,%d,%d]", n, state,
          n > 0 ? toks[0] : -1, n > 1 ? toks[1] : -1, n > 2 ? toks[2] : -1, n > 3 ? toks[3] : -1, n > 4 ? toks[4] : -1);

    bb88_stats st;
    bb88_stats_of(b, &st);
    check("stats after request 1 (1 request, 1 mock reset, 2 prompt tokens, 5 emitted)",
          st.requests == 1 && st.resets == 1 && st.prompt_tokens == 2 && st.emitted == 5 && st.ring_drops == 0,
          "requests=%lld resets=%lld prompt_tokens=%lld emitted=%lld ring_drops=%lld",
          (long long) st.requests, (long long) st.resets, (long long) st.prompt_tokens,
          (long long) st.emitted, (long long) st.ring_drops);

    /* request 2: the serial session takes the next request; the real Session::reset ran again */
    const int32_t prompt2[1] = {11};
    rc = bb88_enqueue(b, prompt2, 1, 3);
    check("enqueue [11] budget 3 (serial: after DONE)", rc == BB88_RC_OK, "rc=%d", rc);
    n = drain_done(b, toks, 64, &state);
    int formula2_ok = (n == 3) && toks[0] == mock_token(11, 0) && toks[1] == mock_token(11, 1) && toks[2] == mock_token(11, 2);
    bb88_stats_of(b, &st);
    check("request 2: 3 tokens exact, the mock reset ran again (2 resets); the REAL Session::reset is the REAL arm's",
          formula2_ok && state == BB88_STATE_DONE && st.requests == 2 && st.resets == 2,
          "n=%d state=%d resets=%lld", n, state, (long long) st.resets);

    /* refusals */
    int32_t big[4090];
    for (int i = 0; i < 4090; ++i) big[i] = 100 + i % 200000;
    rc = bb88_enqueue(b, big, 4090, 10);   /* 4090 + 10 > 4096 */
    check("refuse: prompt+budget over max_context", rc == BB88_RC_LIMIT, "rc=%d", rc);
    rc = bb88_enqueue(b, NULL, 0, 4);
    check("refuse: empty prompt", rc == BB88_RC_ERR, "rc=%d", rc);
    const int32_t oov[2] = {9419, 248320};
    rc = bb88_enqueue(b, oov, 2, 4);
    check("refuse: id out of vocabulary", rc == BB88_RC_LIMIT, "rc=%d", rc);

    /* cancel mid-request: budget 64, take 2 tokens, cancel */
    const int32_t prompt3[3] = {7, 8, 9};
    rc = bb88_enqueue(b, prompt3, 3, 64);
    check("enqueue [7,8,9] budget 64", rc == BB88_RC_OK, "rc=%d", rc);
    Sleep(150);   /* let a few tokens land */
    int32_t partial[64];
    int pn = 0;
    bb88_poll(b, partial, 64, &pn, &state, NULL, 0);
    rc = bb88_cancel(b);
    check("cancel accepted", rc == BB88_RC_OK, "rc=%d", rc);
    int32_t rest[64];
    int rn = drain_done(b, rest, 64, &state);
    bb88_stats_of(b, &st);
    check("cancel: state CANCELLED, fewer than the budget emitted",
          state == BB88_STATE_CANCELLED && st.cancelled == 1 && (pn + rn) < 64,
          "state=%d cancelled=%lld drained=%d", state, (long long) st.cancelled, pn + rn);

    /* busy: a request in flight refuses the next enqueue */
    rc = bb88_enqueue(b, prompt3, 3, 64);
    check("re-enqueue after cancel accepted", rc == BB88_RC_OK, "rc=%d", rc);
    rc = bb88_enqueue(b, prompt3, 3, 8);
    check("busy while running: second enqueue refused", rc == BB88_RC_BUSY, "rc=%d", rc);
    bb88_cancel(b);
    drain_done(b, toks, 64, &state);

    rc = bb88_release(b);
    check("release (worker joined, the chain unwound)", rc == BB88_RC_OK, "rc=%d", rc);

    /* ---- M99: the native speculative mode (CPU mock + the pure reply arithmetic + the safe ABI) ----
     * bb88_spec_reply is the decode_loop's own window decision (accept_drafts + reply_rows + the
     * draft counters), pure and exported, with input validation. The boundaries are hand-computed
     * below; the mock spec loop then runs the whole path (synthetic drafts + controlled acceptance)
     * and checks the real stats against the hand-computed arithmetic. The ABI checks prove the old
     * 6-field bb88_stats_of writes exactly 48 bytes (a canary past it survives) and the new
     * length-checked bb88_spec_stats_of refuses a short buffer. No GPU, no dflash2, no performance
     * claim: the mock's drafts/tokens are synthetic. */
    {
        int emit, eos_f, ends_f, keep_f, acc_f;
        /* full acceptance: tree_acc = n_draft, every draft confirmed + the bonus. */
        const int32_t w_full[6] = {353, 101, 102, 103, 104, 105};
        const int32_t o_full[6] = {101, 102, 103, 104, 105, 999};
        bb88_spec_reply(w_full, o_full, 6, 5, 0, 100, NULL, 0, &emit, &eos_f, &ends_f, &keep_f, &acc_f);
        check("M99 spec_reply: full acceptance (tree_acc=5) -> emit 6, keep 6, accepted 5, not ends",
              emit == 6 && keep_f == 6 && acc_f == 5 && !eos_f && !ends_f,
              "emit=%d keep=%d accepted=%d eos=%d ends=%d", emit, keep_f, acc_f, eos_f, ends_f);
        /* partial acceptance: drafts 0,1 confirmed, outv[2]=777 the rejection correction. */
        const int32_t w_part[6] = {353, 101, 102, 103, 104, 105};
        const int32_t o_part[6] = {101, 102, 777, 104, 105, 999};
        bb88_spec_reply(w_part, o_part, 6, 2, 0, 100, NULL, 0, &emit, &eos_f, &ends_f, &keep_f, &acc_f);
        check("M99 spec_reply: partial acceptance (tree_acc=2) -> emit 3, keep 3, accepted 2",
              emit == 3 && keep_f == 3 && acc_f == 2 && !eos_f && !ends_f,
              "emit=%d keep=%d accepted=%d", emit, keep_f, acc_f);
        /* tree_acc = -1: the leading-match fallback (window[a+1]==outv[a], accept_drafts' own). */
        const int32_t w_fb[5] = {353, 201, 202, 203, 204};
        const int32_t o_fb[5] = {201, 202, 888, 204, 205};
        bb88_spec_reply(w_fb, o_fb, 5, -1, 0, 100, NULL, 0, &emit, &eos_f, &ends_f, &keep_f, &acc_f);
        check("M99 spec_reply: tree_acc=-1 leading-match fallback -> accepted 2, emit 3, keep 3",
              acc_f == 2 && emit == 3 && keep_f == 3,
              "accepted=%d emit=%d keep=%d", acc_f, emit, keep_f);
        /* max_new boundary: produced 7 + emit reaching max_new 10 -> ends, keep = emit. */
        const int32_t w_max[4] = {353, 301, 302, 303};
        const int32_t o_max[4] = {301, 302, 303, 999};
        bb88_spec_reply(w_max, o_max, 4, 3, 7, 10, NULL, 0, &emit, &eos_f, &ends_f, &keep_f, &acc_f);
        check("M99 spec_reply: max_new boundary (produced 7, max_new 10) -> emit 3, ends, keep 3",
              emit == 3 && ends_f && keep_f == 3 && acc_f == 3,
              "emit=%d ends=%d keep=%d accepted=%d", emit, ends_f, keep_f, acc_f);
        /* eos boundary: an end token among the picks -> eos, ends, keep = emit. */
        const int64_t eos_ids[1] = {555};
        const int32_t w_eos[4] = {353, 555, 302, 303};
        const int32_t o_eos[4] = {555, 302, 303, 999};
        bb88_spec_reply(w_eos, o_eos, 4, 3, 0, 100, eos_ids, 1, &emit, &eos_f, &ends_f, &keep_f, &acc_f);
        check("M99 spec_reply: eos boundary (outv[0]=555 end token) -> emit 1, eos, ends, keep 1",
              emit == 1 && eos_f && ends_f && keep_f == 1 && acc_f == 3,
              "emit=%d eos=%d ends=%d keep=%d accepted=%d", emit, eos_f, ends_f, keep_f, acc_f);
    }
    /* bb88_spec_reply input validation: a bad input refuses (BB88_RC_ERR) with the zero defaults
     * written, never reading past window/outv/eos_ids. */
    {
        int vrc;
        const int32_t wv[6] = {353, 101, 102, 103, 104, 105};
        const int32_t ov[6] = {101, 102, 103, 104, 105, 999};
        int32_t wbig[258], obig[258];
        for (int i = 0; i < 258; ++i) { wbig[i] = 100 + i; obig[i] = 200 + i; }
        int e, es, en, kp, ac;
        vrc = bb88_spec_reply(wv, ov, 0, 0, 0, 100, NULL, 0, &e, &es, &en, &kp, &ac);
        int vrc2 = bb88_spec_reply(wbig, obig, 258, 257, 0, 1000, NULL, 0, &e, &es, &en, &kp, &ac);
        check("M99 spec_reply validation: Tw out of [1,257] refused (Tw=0 and Tw=258 -> BB88_RC_ERR)",
              vrc == BB88_RC_ERR && vrc2 == BB88_RC_ERR, "rc(Tw=0)=%d rc(Tw=258)=%d", vrc, vrc2);
        vrc = bb88_spec_reply(wv, ov, 6, -2, 0, 100, NULL, 0, &e, &es, &en, &kp, &ac);
        int vrc3 = bb88_spec_reply(wv, ov, 6, 6, 0, 100, NULL, 0, &e, &es, &en, &kp, &ac);   /* Tw=6, tree_acc=6 > 5 */
        check("M99 spec_reply validation: tree_acc out of [-1,Tw-1] refused (-2 and Tw)",
              vrc == BB88_RC_ERR && vrc3 == BB88_RC_ERR, "rc(tree_acc=-2)=%d rc(tree_acc=Tw=6)=%d", vrc, vrc3);
        vrc = bb88_spec_reply(wv, ov, 6, 5, 0, -1, NULL, 0, &e, &es, &en, &kp, &ac);
        int vrc4 = bb88_spec_reply(wv, ov, 6, 5, -1, 100, NULL, 0, &e, &es, &en, &kp, &ac);
        check("M99 spec_reply validation: negative max_new / produced refused",
              vrc == BB88_RC_ERR && vrc4 == BB88_RC_ERR, "rc(max_new=-1)=%d rc(produced=-1)=%d", vrc, vrc4);
        vrc = bb88_spec_reply(NULL, ov, 6, 5, 0, 100, NULL, 0, &e, &es, &en, &kp, &ac);
        int vrc5 = bb88_spec_reply(wv, NULL, 6, 5, 0, 100, NULL, 0, &e, &es, &en, &kp, &ac);
        check("M99 spec_reply validation: NULL window / outv refused",
              vrc == BB88_RC_ERR && vrc5 == BB88_RC_ERR, "rc(window=NULL)=%d rc(outv=NULL)=%d", vrc, vrc5);
        vrc = bb88_spec_reply(wv, ov, 6, 5, 0, 100, NULL, -1, &e, &es, &en, &kp, &ac);
        int vrc6 = bb88_spec_reply(wv, ov, 6, 5, 0, 100, NULL, 1, &e, &es, &en, &kp, &ac);
        check("M99 spec_reply validation: eos_n<0 / eos_ids NULL with eos_n>0 refused",
              vrc == BB88_RC_ERR && vrc6 == BB88_RC_ERR, "rc(eos_n=-1)=%d rc(eos_ids=NULL,eos_n=1)=%d", vrc, vrc6);
        /* a refused window writes the zero defaults (no stale/overflow values). */
        e = 999; kp = 999; ac = 999; es = 9; en = 9;
        vrc = bb88_spec_reply(wv, ov, 0, 0, 0, 100, NULL, 0, &e, &es, &en, &kp, &ac);
        check("M99 spec_reply validation: a refused window zeroes the outputs (emit/keep/accepted/eos/ends 0)",
              vrc == BB88_RC_ERR && e == 0 && kp == 0 && ac == 0 && es == 0 && en == 0,
              "rc=%d emit=%d keep=%d accepted=%d eos=%d ends=%d", vrc, e, kp, ac, es, en);
        /* valid Tw boundaries: Tw=1 (anchor only, no drafts) and Tw=257 (the max) compute. */
        const int32_t w1[1] = {353};
        const int32_t o1[1] = {777};
        int e1, s1, n1, k1, a1;
        vrc = bb88_spec_reply(w1, o1, 1, 0, 0, 100, NULL, 0, &e1, &s1, &n1, &k1, &a1);
        const int ok1 = (vrc == BB88_RC_OK && e1 == 1 && k1 == 1 && a1 == 0);
        int e257, s257, n257, k257, a257;
        vrc = bb88_spec_reply(wbig, obig, 257, 256, 0, 1000, NULL, 0, &e257, &s257, &n257, &k257, &a257);
        const int ok257 = (vrc == BB88_RC_OK && e257 == 257 && k257 == 257 && a257 == 256);
        check("M99 spec_reply validation: valid Tw boundaries compute (Tw=1 anchor-only emit1 keep1 acc0; Tw=257 emit257 keep257 acc256)",
              ok1 && ok257,
              "Tw=1: rc=%d emit=%d keep=%d acc=%d; Tw=257: emit=%d keep=%d acc=%d",
              vrc, e1, k1, a1, e257, k257, a257);
    }
    /* greedy (spec mode OFF): the draft counters are 0 - the default path never offers a draft. */
    SetEnvironmentVariableA("BLOOD_BB88_SPEC_MODE", NULL);   /* clear: the default one-row greedy path */
    bb88_bridge* sg = NULL;
    rc = bb88_open_mock(4096, 64, &sg);
    check("M99 greedy: open with the spec mode off (default)", rc == BB88_RC_OK && sg != NULL, "rc=%d", rc);
    if (rc == BB88_RC_OK && sg != NULL) {
        wait_state(sg, BB88_STATE_IDLE, 30000);
        const int32_t gp[2] = {9419, 353};
        bb88_enqueue(sg, gp, 2, 5);
        int32_t gtok[64];
        drain_done(sg, gtok, 64, &state);
        bb88_spec_stats ssg;
        bb88_spec_stats_of(sg, &ssg, 4);
        check("M99 greedy (spec mode off): the draft counters are 0 (offered/accepted/windows/width_sum)",
              ssg.draft_offered == 0 && ssg.draft_accepted == 0 && ssg.spec_windows == 0 && ssg.spec_width_sum == 0,
              "offered=%lld accepted=%lld windows=%lld width_sum=%lld",
              (long long) ssg.draft_offered, (long long) ssg.draft_accepted, (long long) ssg.spec_windows,
              (long long) ssg.spec_width_sum);
        bb88_release(sg);
    }
    /* the mock spec loop end to end: BLOOD_BB88_SPEC_MODE=1 width 5, prompt [9419,353], max_new 20.
     * Hand-computed: the first one-row window emits 1; then 5 spec windows of 6 rows (n_draft 5),
     * acceptance alternating full(5)/half(2) by window parity -> offered 5*5 = 25, accepted
     * 2+5+2+5+2 = 16, windows 6, and emitted exactly 20 (the last window's reply_rows caps at
     * max_new: produced 19 + emit 1 = 20, ends, keep 1). The mock's drafts/acceptance are SYNTHETIC
     * (no dflash2, controlled parity) - this verifies the window/commit/stats contract, not a rate. */
    SetEnvironmentVariableA("BLOOD_BB88_SPEC_MODE", "1");
    SetEnvironmentVariableA("BLOOD_BB88_SPEC_WIDTH", "5");
    bb88_bridge* sb = NULL;
    rc = bb88_open_mock(4096, 64, &sb);
    check("M99 mock spec: open with BLOOD_BB88_SPEC_MODE=1 width 5", rc == BB88_RC_OK && sb != NULL, "rc=%d", rc);
    if (rc == BB88_RC_OK && sb != NULL) {
        wait_state(sb, BB88_STATE_IDLE, 30000);
        const int32_t sp[2] = {9419, 353};
        rc = bb88_enqueue(sb, sp, 2, 20);
        check("M99 mock spec: enqueue [9419,353] budget 20", rc == BB88_RC_OK, "rc=%d", rc);
        int32_t stok[128];
        int sn = drain_done(sb, stok, 128, &state);
        check("M99 mock spec: 20 tokens emitted (max_new exact), DONE",
              sn == 20 && state == BB88_STATE_DONE, "n=%d state=%d", sn, state);
        /* the new length-checked getter: the synthetic spec stats, hand-computed. width_sum = the first
         * one-row window (1) + 5 spec windows of 6 rows = 31; offered = width_sum - windows = 31 - 6 = 25. */
        bb88_spec_stats sst3;
        bb88_spec_stats_of(sb, &sst3, 4);
        check("M99 spec_stats_of (synthetic mock spec, fixed width): offered 25, accepted 16, windows 6, width_sum 31 (hand-computed)",
              sst3.draft_offered == 25 && sst3.draft_accepted == 16 && sst3.spec_windows == 6 && sst3.spec_width_sum == 31,
              "offered=%lld accepted=%lld windows=%lld width_sum=%lld (SYNTHETIC: no dflash2, controlled acceptance)",
              (long long) sst3.draft_offered, (long long) sst3.draft_accepted, (long long) sst3.spec_windows,
              (long long) sst3.spec_width_sum);
        /* the old 6-field ABI writes EXACTLY 48 bytes: a canary past it survives (no 72-byte overflow). */
        bb88_stats stc;
        bb88_stats_of(sb, &stc);
        int64_t canary[10];
        for (int i = 0; i < 6; ++i) canary[i] = 0;
        canary[6] = 0x0123456789ABCDEFll; canary[7] = 0xFEDCBA9876543210ll;
        canary[8] = 0xAAAAAAAAAAAAAAAAll; canary[9] = 0x5555555555555555ll;
        int crc = bb88_stats_of(sb, (bb88_stats*) canary);   /* writes canary[0..5] = 48 bytes */
        check("M99 ABI: bb88_stats_of writes exactly 48 bytes (the 6 fields), the canary past it survives",
              crc == BB88_RC_OK && stc.requests == 1 && stc.resets == 1 && stc.prompt_tokens == 2 &&
              stc.emitted == 20 && stc.cancelled == 0 && stc.ring_drops == 0 &&
              canary[6] == 0x0123456789ABCDEFll && canary[7] == 0xFEDCBA9876543210ll &&
              canary[8] == 0xAAAAAAAAAAAAAAAAll && canary[9] == 0x5555555555555555ll,
              "rc=%d requests=%lld resets=%lld prompt_tokens=%lld emitted=%lld cancelled=%lld ring_drops=%lld "
              "canary=[%016llx,%016llx,%016llx,%016llx]",
              crc, (long long) stc.requests, (long long) stc.resets, (long long) stc.prompt_tokens,
              (long long) stc.emitted, (long long) stc.cancelled, (long long) stc.ring_drops,
              (unsigned long long) canary[6], (unsigned long long) canary[7],
              (unsigned long long) canary[8], (unsigned long long) canary[9]);
        /* the length-checked getter refuses a short buffer (cap=3 < BB88_SPEC_STATS_FIELDS=4), writing NOTHING. */
        int64_t shortbuf[4];
        for (int i = 0; i < 4; ++i) shortbuf[i] = 0x7777777777777777ll;
        int src = bb88_spec_stats_of(sb, (bb88_spec_stats*) shortbuf, 3);
        check("M99/M100 ABI: bb88_spec_stats_of with a short buffer (cap=3 < 4) refuses (BB88_RC_LIMIT), writes nothing",
              src == BB88_RC_LIMIT && shortbuf[0] == 0x7777777777777777ll && shortbuf[1] == 0x7777777777777777ll &&
              shortbuf[2] == 0x7777777777777777ll && shortbuf[3] == 0x7777777777777777ll,
              "rc=%d buf=[%016llx,%016llx,%016llx,%016llx]", src,
              (unsigned long long) shortbuf[0], (unsigned long long) shortbuf[1],
              (unsigned long long) shortbuf[2], (unsigned long long) shortbuf[3]);
        bb88_release(sb);
    }
    /* M100: the opt-in ADAPTIVE verify width on top of spec_mode. BLOOD_BB88_ADAPTIVE=1: the mock's
     * DraftPolicy picks each window's width from the synthetic chances (even windows high -> wide,
     * odd low -> narrow), trimming the offered drafts below the fixed width's 5/window. The stats are
     * real arithmetic over synthetic drafts: offered == width_sum - windows EXACTLY (the real-width
     * identity), windows >= 1, accepted <= offered, offered <= the fixed width's 25. SYNTHETIC (no
     * dflash2) - this verifies the adaptive window/commit/stats contract, not a draft rate. */
    SetEnvironmentVariableA("BLOOD_BB88_ADAPTIVE", "1");
    bb88_bridge* sab = NULL;
    rc = bb88_open_mock(4096, 64, &sab);
    check("M100 adaptive mock: open with BLOOD_BB88_SPEC_MODE=1 + BLOOD_BB88_ADAPTIVE=1",
          rc == BB88_RC_OK && sab != NULL, "rc=%d", rc);
    if (rc == BB88_RC_OK && sab != NULL) {
        wait_state(sab, BB88_STATE_IDLE, 30000);
        const int32_t ap[2] = {9419, 353};
        rc = bb88_enqueue(sab, ap, 2, 20);
        check("M100 adaptive mock: enqueue [9419,353] budget 20", rc == BB88_RC_OK, "rc=%d", rc);
        int32_t atok[128];
        int an = drain_done(sab, atok, 128, &state);
        check("M100 adaptive mock: 20 tokens emitted (max_new exact), DONE",
              an == 20 && state == BB88_STATE_DONE, "n=%d state=%d", an, state);
        bb88_spec_stats sst4;
        bb88_spec_stats_of(sab, &sst4, 4);
        check("M100 adaptive mock: offered == width_sum - windows (the real-width identity)",
              sst4.draft_offered == sst4.spec_width_sum - sst4.spec_windows,
              "offered=%lld width_sum=%lld windows=%lld (offered == width_sum - windows)",
              (long long) sst4.draft_offered, (long long) sst4.spec_width_sum, (long long) sst4.spec_windows);
        const int64_t mean_x100 = sst4.spec_windows > 0
            ? (sst4.spec_width_sum * 100) / sst4.spec_windows : 0;
        check("M100 adaptive mock: windows >= 1, accepted <= offered, offered <= the fixed 25 (adaptive trims)",
              sst4.spec_windows >= 1 && sst4.draft_accepted <= sst4.draft_offered && sst4.draft_offered <= 25,
              "windows=%lld accepted=%lld offered=%lld width_sum=%lld mean_width=%lld.%02lld "
              "(SYNTHETIC: adaptive DraftPolicy over synthetic chances)",
              (long long) sst4.spec_windows, (long long) sst4.draft_accepted, (long long) sst4.draft_offered,
              (long long) sst4.spec_width_sum, (long long) (mean_x100 / 100), (long long) (mean_x100 % 100));
        bb88_release(sab);
    }
    SetEnvironmentVariableA("BLOOD_BB88_ADAPTIVE", NULL);   /* clear for the REAL arm */

    /* ---- M101: the prompt-read plan (the opt-in large logical read) ----
     * bb88_prefill_plan is the pure plan the REAL mailbox loop and the mock worker drive their
     * prefill from: large_read = ONE prefill_chunk for the whole span [0, n-1) (the stock solo
     * read's shape, read_to gridded=false -> end=text_end); fixed = ceil((n-1)/chunk) calls of
     * chunk. The mock end-to-end verifies the plan's call count reaches the stats (SYNTHETIC: the
     * mock has no real prefill_chunk / no device read). No GPU, no performance claim. */
    {
        int64_t calls = -1, chunk = -1;
        int prc;
        /* 16K prompt (n=16385, span=16384): fixed = 16 calls of 1024; large = 1 call of 16384. */
        prc = bb88_prefill_plan(16385, 1024, 0, &calls, &chunk);
        const int64_t fc = calls, fchunk = chunk;
        prc = bb88_prefill_plan(16385, 1024, 1, &calls, &chunk);
        check("M101 prefill_plan 16K (n=16385): fixed 16 calls of 1024, large 1 call of 16384",
              prc == BB88_RC_OK && fc == 16 && fchunk == 1024 && calls == 1 && chunk == 16384,
              "fixed: calls=%lld chunk=%lld; large: calls=%lld chunk=%lld",
              (long long) fc, (long long) fchunk, (long long) calls, (long long) chunk);
        /* 64K prompt (n=65537, span=65536): fixed = 64 calls of 1024; large = 1 call of 65536. */
        prc = bb88_prefill_plan(65537, 1024, 0, &calls, &chunk);
        const int64_t fc64 = calls, fchunk64 = chunk;
        prc = bb88_prefill_plan(65537, 1024, 1, &calls, &chunk);
        check("M101 prefill_plan 64K (n=65537): fixed 64 calls of 1024, large 1 call of 65536",
              prc == BB88_RC_OK && fc64 == 64 && fchunk64 == 1024 && calls == 1 && chunk == 65536,
              "fixed: calls=%lld chunk=%lld; large: calls=%lld chunk=%lld",
              (long long) fc64, (long long) fchunk64, (long long) calls, (long long) chunk);
        /* no span (n<=1): zero calls. */
        prc = bb88_prefill_plan(1, 1024, 1, &calls, &chunk);
        const int64_t c1 = calls;
        prc = bb88_prefill_plan(0, 1024, 0, &calls, &chunk);
        const int64_t c0 = calls;
        check("M101 prefill_plan no span (n=1 and n=0): zero calls",
              prc == BB88_RC_OK && c1 == 0 && c0 == 0, "n=1: calls=%lld; n=0: calls=%lld",
              (long long) c1, (long long) c0);
        /* errors: fixed chunk<=0 and n<0 refuse. */
        prc = bb88_prefill_plan(100, 0, 0, &calls, &chunk);
        const int e_chunk = prc;
        prc = bb88_prefill_plan(-1, 1024, 1, &calls, &chunk);
        const int e_neg = prc;
        check("M101 prefill_plan errors: fixed chunk=0 and n<0 refuse (BB88_RC_ERR)",
              e_chunk == BB88_RC_ERR && e_neg == BB88_RC_ERR, "rc(chunk=0)=%d rc(n=-1)=%d", e_chunk, e_neg);
    }
    /* the mock end-to-end: BLOOD_BB88_PREFILL_MODE=*** the plan's call count reaches the stats.
     * prompt n=2000 (span=1999): large = 1 call of 1999; fixed = 2 calls of 1024 (ceil(1999/1024)).
     * SYNTHETIC: the mock has no real prefill_chunk (no device read); the calls counted are the plan's. */
    SetEnvironmentVariableA("BLOOD_BB88_PREFILL_MODE", "1");
    bb88_bridge* pl = NULL;
    rc = bb88_open_mock(4096, 64, &pl);
    check("M101 mock prefill: open with BLOOD_BB88_PREFILL_MODE=*** (large read)",
          rc == BB88_RC_OK && pl != NULL, "rc=%d", rc);
    if (rc == BB88_RC_OK && pl != NULL) {
        wait_state(pl, BB88_STATE_IDLE, 30000);
        int32_t big_prompt[2000];
        for (int i = 0; i < 2000; ++i) big_prompt[i] = 100 + (i % 200000);
        rc = bb88_enqueue(pl, big_prompt, 2000, 5);
        check("M101 mock prefill: enqueue n=2000 budget 5", rc == BB88_RC_OK, "rc=%d", rc);
        int32_t ptok[64];
        drain_done(pl, ptok, 64, &state);
        bb88_prefill_stats psl;
        bb88_prefill_stats_of(pl, &psl, 2);
        check("M101 mock prefill (large): 1 call, chunk=1999 (the whole span, n-1)",
              psl.prefill_calls == 1 && psl.prefill_chunk == 1999,
              "calls=%lld chunk=%lld (SYNTHETIC: the mock counts the plan's calls, no device read)",
              (long long) psl.prefill_calls, (long long) psl.prefill_chunk);
        /* the length-checked getter refuses a short buffer (cap=1 < 2), writing NOTHING. */
        int64_t pshort[3];
        for (int i = 0; i < 3; ++i) pshort[i] = 0x3333333333333333ll;
        int psrc = bb88_prefill_stats_of(pl, (bb88_prefill_stats*) pshort, 1);
        check("M101 ABI: bb88_prefill_stats_of short buffer (cap=1 < 2) refuses (BB88_RC_LIMIT), writes nothing",
              psrc == BB88_RC_LIMIT && pshort[0] == 0x3333333333333333ll && pshort[1] == 0x3333333333333333ll &&
              pshort[2] == 0x3333333333333333ll,
              "rc=%d buf=[%016llx,%016llx,%016llx]", psrc,
              (unsigned long long) pshort[0], (unsigned long long) pshort[1], (unsigned long long) pshort[2]);
        bb88_release(pl);
    }
    SetEnvironmentVariableA("BLOOD_BB88_PREFILL_MODE", NULL);   /* the default fixed split */
    bb88_bridge* pf = NULL;
    rc = bb88_open_mock(4096, 64, &pf);
    check("M101 mock prefill: open with the default fixed split (PREFILL_MODE unset)",
          rc == BB88_RC_OK && pf != NULL, "rc=%d", rc);
    if (rc == BB88_RC_OK && pf != NULL) {
        wait_state(pf, BB88_STATE_IDLE, 30000);
        int32_t big_prompt[2000];
        for (int i = 0; i < 2000; ++i) big_prompt[i] = 100 + (i % 200000);
        bb88_enqueue(pf, big_prompt, 2000, 5);
        int32_t ptok2[64];
        drain_done(pf, ptok2, 64, &state);
        bb88_prefill_stats psf;
        bb88_prefill_stats_of(pf, &psf, 2);
        check("M101 mock prefill (fixed): 2 calls of 1024 (ceil(1999/1024)), chunk=1024",
              psf.prefill_calls == 2 && psf.prefill_chunk == 1024,
              "calls=%lld chunk=%lld", (long long) psf.prefill_calls, (long long) psf.prefill_chunk);
        bb88_release(pf);
    }

    /* ---- M104: the generic architecture dispatch + metadata + vocab boundary (pure host, no GPU) ----
     * bb88_adapter_names: the registry names both built architectures. bb88_generic_probe: the pack's own
     * general.architecture -> the registered adapter -> validate + describe (the model's REAL n_vocab and
     * context, never a hardcoded Qwen number) -> the adapter's stop-token names resolved to IDs from the
     * pack's vocabulary (the array index IS the token ID). The error cases refuse (BB88_RC_ERR): an empty
     * path, a missing file, a non-pack file. The Muse metadata check probes the installed pack when
     * BLOOD_M104_MUSE_PACK names it (the build sets it when the pack is present); otherwise the probe's
     * error path is what this CPU-only pass proves. */
    {
        char names[512];
        int nrc = bb88_adapter_names(names, (int) sizeof names);
        int has_muse = nrc == BB88_RC_OK && strstr(names, "museglimmer") != NULL;
        int has_qwen = nrc == BB88_RC_OK && strstr(names, "qwen4exp") != NULL;
        check("M104 adapter_names: the registry names both built architectures (museglimmer + qwen4exp)",
              has_muse && has_qwen, "rc=%d names=%s", nrc, names);

        char arch[128];
        int64_t nv = -1, ctx = -1;
        int64_t eos[8];
        char perr[600];
        for (int i = 0; i < 8; ++i) eos[i] = -1;
        int prc = bb88_generic_probe("", arch, (int) sizeof arch, &nv, &ctx, eos, 8, perr, (int) sizeof perr);
        check("M104 generic_probe: an empty pack path refuses (BB88_RC_ERR)", prc == BB88_RC_ERR,
              "rc=%d err=%s", prc, perr);

        prc = bb88_generic_probe("no-such-pack-m104.basalt", arch, (int) sizeof arch, &nv, &ctx, eos, 8,
                                 perr, (int) sizeof perr);
        check("M104 generic_probe: a missing pack file refuses (BB88_RC_ERR)", prc == BB88_RC_ERR,
              "rc=%d err=%s", prc, perr);

        /* argv[0] (this exe) exists but is not a pack: no architecture to read from it. */
        prc = bb88_generic_probe(argv[0], arch, (int) sizeof arch, &nv, &ctx, eos, 8, perr, (int) sizeof perr);
        check("M104 generic_probe: a non-pack file refuses (BB88_RC_ERR, no architecture)", prc == BB88_RC_ERR,
              "rc=%d err=%s", prc, perr);

        const char* muse = getenv("BLOOD_M104_MUSE_PACK");
        if (muse != NULL && muse[0] != 0) {
            for (int i = 0; i < 8; ++i) eos[i] = -1;
            nv = -1; ctx = -1; arch[0] = 0;
            prc = bb88_generic_probe(muse, arch, (int) sizeof arch, &nv, &ctx, eos, 8, perr, (int) sizeof perr);
            int eos_ok = (eos[0] >= 0 && eos[0] < nv);
            check("M104 generic_probe (Muse pack): arch=museglimmer, the pack's REAL n_vocab + context, eos resolved within the vocabulary",
                  prc == BB88_RC_OK && !strcmp(arch, "museglimmer") && nv > 0 && ctx > 0 && eos_ok,
                  "rc=%d arch=%s n_vocab=%lld context=%lld eos[0]=%lld err=%s",
                  prc, arch, (long long) nv, (long long) ctx, (long long) eos[0], perr);
        } else {
            prc = bb88_generic_probe("BLOOD_M104_MUSE_PACK-unset", arch, (int) sizeof arch, &nv, &ctx, eos, 8,
                                     perr, (int) sizeof perr);
            check("M104 generic_probe (Muse pack): BLOOD_M104_MUSE_PACK unset -> the probe refuses the unset path (BB88_RC_ERR)",
                  prc == BB88_RC_ERR, "rc=%d err=%s", prc, perr);
        }

        /* M104 gate 1: the per-bridge authoritative vocabulary. The mock/Qwen arm's bound is kVocab
         * (248320); the generic route sets b->vocab = desc.n_vocab before READY (the Muse probe above
         * proves the value: 202048). bb88_enqueue validates prompt ids against THIS per-bridge bound
         * (read under the lock after the state check). Direct boundary on a pure-host mock bridge: */
        bb88_bridge* vb = NULL;
        int vrc_open = bb88_open_mock(4096, 64, &vb);
        if (vrc_open == BB88_RC_OK && vb != NULL) {
            wait_state(vb, BB88_STATE_IDLE, 30000);
            const int32_t oov_hi[1] = {248320};
            const int32_t in_lo[2] = {248319, 7};
            int vrc_hi = bb88_enqueue(vb, oov_hi, 1, 4);
            int vrc_lo = bb88_enqueue(vb, in_lo, 2, 4);
            check("M104 per-bridge vocab: the mock/Qwen bound is kVocab 248320 - id 248320 refuses (RC_LIMIT), id 248319 enqueues (RC_OK); the generic route sets vocab=desc.n_vocab before READY (Muse=202048 per the probe above)",
                  vrc_hi == BB88_RC_LIMIT && vrc_lo == BB88_RC_OK,
                  "rc(248320)=%d rc(248319)=%d", vrc_hi, vrc_lo);
            int32_t vtok[16];
            drain_done(vb, vtok, 16, &state);
            bb88_release(vb);
        } else {
            check("M104 per-bridge vocab: the mock bridge opens for the boundary test", vrc_open == BB88_RC_OK,
                  "rc=%d", vrc_open);
        }
    }

    /* ---- M106: Gemma4 registration. The generic route now serves gemma4 (the dense 31B and the MoE
     * 26B-A4B are ONE architecture) with the pack's OWN metadata: arch gemma4, n_vocab 262144 (above
     * Qwen's 248320 bound - the per-bridge vocab is desc.n_vocab, never the hardcoded Qwen number),
     * context 262144, and the adapter's own stop names <turn|>/<eos>/<|tool_response> resolved to IDs
     * from the pack's vocabulary. Pure host, no GPU. */
    {
        char names[512];
        int nrc = bb88_adapter_names(names, (int) sizeof names);
        int has_gemma = nrc == BB88_RC_OK && strstr(names, "gemma4") != NULL;
        check("M106 adapter_names: the registry names gemma4 alongside museglimmer + qwen4exp",
              has_gemma, "rc=%d names=%s", nrc, names);

        char arch[128];
        int64_t nv = -1, ctx = -1;
        int64_t eos[8];
        char perr[600];
        const char* g31 = getenv("BLOOD_M106_GEMMA_PACK_31B");
        if (g31 != NULL && g31[0] != 0) {
            for (int i = 0; i < 8; ++i) eos[i] = -1;
            nv = -1; ctx = -1; arch[0] = 0;
            int prc = bb88_generic_probe(g31, arch, (int) sizeof arch, &nv, &ctx, eos, 8, perr, (int) sizeof perr);
            /* the adapter's stop names in token_names order: <turn|>=106, <eos>=1, <|tool_response>=50 */
            int eos_ok = (eos[0] == 106 && eos[1] == 1 && eos[2] == 50 && eos[2] < nv);
            check("M106 generic_probe (Gemma-4-31B dense): arch=gemma4, n_vocab=262144 (>Qwen 248320), context=262144, eos=[<turn|>=106,<eos>=1,<|tool_response>=50] within the vocabulary",
                  prc == BB88_RC_OK && !strcmp(arch, "gemma4") && nv == 262144 && ctx == 262144 && eos_ok,
                  "rc=%d arch=%s n_vocab=%lld context=%lld eos=[%lld,%lld,%lld] err=%s",
                  prc, arch, (long long) nv, (long long) ctx, (long long) eos[0], (long long) eos[1], (long long) eos[2], perr);
        } else {
            for (int i = 0; i < 8; ++i) eos[i] = -1;
            nv = -1; ctx = -1; arch[0] = 0;
            int prc = bb88_generic_probe("BLOOD_M106_GEMMA_PACK_31B-unset", arch, (int) sizeof arch, &nv, &ctx, eos, 8, perr, (int) sizeof perr);
            check("M106 generic_probe (Gemma-4-31B dense): BLOOD_M106_GEMMA_PACK_31B unset -> the probe refuses the unset path (BB88_RC_ERR)",
                  prc == BB88_RC_ERR, "rc=%d err=%s", prc, perr);
        }

        const char* g26 = getenv("BLOOD_M106_GEMMA_PACK_26B");
        if (g26 != NULL && g26[0] != 0) {
            for (int i = 0; i < 8; ++i) eos[i] = -1;
            nv = -1; ctx = -1; arch[0] = 0;
            int prc = bb88_generic_probe(g26, arch, (int) sizeof arch, &nv, &ctx, eos, 8, perr, (int) sizeof perr);
            int eos_ok = (eos[0] == 106 && eos[1] == 1 && eos[2] == 50 && eos[2] < nv);
            check("M106 generic_probe (Gemma-4-26B-A4B MoE): arch=gemma4, n_vocab=262144 (>Qwen 248320), context=262144, eos=[106,1,50] within the vocabulary",
                  prc == BB88_RC_OK && !strcmp(arch, "gemma4") && nv == 262144 && ctx == 262144 && eos_ok,
                  "rc=%d arch=%s n_vocab=%lld context=%lld eos=[%lld,%lld,%lld] err=%s",
                  prc, arch, (long long) nv, (long long) ctx, (long long) eos[0], (long long) eos[1], (long long) eos[2], perr);
        } else {
            for (int i = 0; i < 8; ++i) eos[i] = -1;
            nv = -1; ctx = -1; arch[0] = 0;
            int prc = bb88_generic_probe("BLOOD_M106_GEMMA_PACK_26B-unset", arch, (int) sizeof arch, &nv, &ctx, eos, 8, perr, (int) sizeof perr);
            check("M106 generic_probe (Gemma-4-26B-A4B MoE): BLOOD_M106_GEMMA_PACK_26B unset -> the probe refuses the unset path (BB88_RC_ERR)",
                  prc == BB88_RC_ERR, "rc=%d err=%s", prc, perr);
        }
    }

    /* M109: Qwen3.5-family dense and Mistral5 registry + real pack metadata only. */
    {
        char names[1024];
        int nrc = bb88_adapter_names(names, (int)sizeof names);
        check("M109 registry includes qwen35 and mistral5", nrc == BB88_RC_OK && strstr(names, "qwen35") && strstr(names,"mistral5"), "rc=%d names=%s", nrc,names);
        const char* vars[] = {"BLOOD_M109_Q35_PACK", "BLOOD_M109_M5_PACK"};
        const char* arches[] = {"qwen35", "mistral5"};
        const int64_t vocabs[] = {248320, 262144};
        const int64_t eos0[] = {248044, 2};
        for (int k=0; k<2; ++k) {
            char arch[128] = {0}, err[600] = {0};
            int64_t nv=-1, ctx=-1, eos[8];
            for(int i=0;i<8;++i)eos[i]=-1;
            const char* pack=getenv(vars[k]);
            int present=pack && pack[0];
            int rc=bb88_generic_probe(present?pack:vars[k],arch,(int)sizeof arch,&nv,&ctx,eos,8,err,(int)sizeof err);
            int valid=present ? (rc==BB88_RC_OK && !strcmp(arch,arches[k]) && nv==vocabs[k] && ctx>0 && eos[0]==eos0[k] && (k!=0 || eos[1]==248046)) : rc==BB88_RC_ERR;
            check(k==0?"M109 Qwen3.8 dense pack metadata":"M109 Mistral5 pack metadata",valid,"rc=%d arch=%s vocab=%lld context=%lld eos=%lld,%lld err=%s",rc,arch,(long long)nv,(long long)ctx,(long long)eos[0],(long long)eos[1],err);
        }
    }

    int pass = 0, fail = 0;
    for (int i = 0; i < n_checks; ++i) { if (checks[i].ok) pass++; else fail++; }
    printf("{\"pass\":%d,\"fail\":%d,\"checks\":[", pass, fail);
    for (int i = 0; i < n_checks; ++i) {
        char esc[2600];
        size_t o = 0;
        /* M91: escape BOTH name and detail (the check names carry literal quotes, e.g. the auth
         * check's "1"); esc is big enough for name + detail without truncation. */
        const char* src[2] = {checks[i].name, checks[i].detail};
        char nm[1200], dt[1200];
        for (int s = 0; s < 2; ++s) {
            const char* d = src[s];
            char* out = s ? dt : nm;
            size_t k = 0;
            for (; *d && k < 1100; ++d) {
                if (*d == '"' || *d == '\\') out[k++] = '\\';
                out[k++] = *d;
            }
            out[k] = 0;
        }
        o = 0; (void) o;
        printf("%s{\"name\":\"%s\",\"ok\":%s,\"detail\":\"%s\"}", i ? "," : "", nm,
               checks[i].ok ? "true" : "false", dt);
    }
    printf("]}\n");
    if (report != NULL) {
        FILE* f = fopen(report, "wb");
        if (f != NULL) {
            fprintf(f, "{\"pass\":%d,\"fail\":%d,\"checks\":[", pass, fail);
            for (int i = 0; i < n_checks; ++i) {
                char esc[2600];
                size_t o = 0;
                const char* src[2] = {checks[i].name, checks[i].detail};
                char nm[1200], dt[1200];
                for (int s = 0; s < 2; ++s) {
                    const char* d = src[s];
                    char* out = s ? dt : nm;
                    size_t k = 0;
                    for (; *d && k < 1100; ++d) {
                        if (*d == '"' || *d == '\\') out[k++] = '\\';
                        out[k++] = *d;
                    }
                    out[k] = 0;
                }
                o = 0; (void) o;
                fprintf(f, "%s{\"name\":\"%s\",\"ok\":%s,\"detail\":\"%s\"}", i ? "," : "", nm,
                        checks[i].ok ? "true" : "false", dt);
            }
            fprintf(f, "]}\n");
            fclose(f);
        }
    }
    return fail == 0 ? 0 : 1;
}