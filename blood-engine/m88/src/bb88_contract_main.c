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