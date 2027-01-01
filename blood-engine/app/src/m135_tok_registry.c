// M148: slot registry for the Blood Qwen4 tokenizer handles, with process-level residency.
// A slot holds the serialized M131Tok blob keyed by a 64-bit hash of the three pack tables
// (tokenizer/vocab.json, merges.txt, token_type.json). bb_m135_reg_find reuses an existing slot
// with the same table identity (refcount++), so repeated requests on the same pack skip the
// ~0.8 s table load and the ~37 MB serialization entirely. Handles are (gen << 20) | slot:
// gen increments when a slot is (re)used or freed, so a stale/closed handle never aliases a
// later occupant (m135_resolve fails closed). The app's m89 lanes are serial accept loops -
// one request at a time, no locking needed.
#define _CRT_SECURE_NO_WARNINGS
#include <stdlib.h>
#include <string.h>

#define M135_SLOTS 128
typedef struct {
    void *blob;
    unsigned long long len;
    unsigned long long key;
    unsigned long long gen;
    unsigned int refcount;
} m135_slot;
static m135_slot g_m135[M135_SLOTS];

static unsigned long long m135_cookie(int i) {
    return (g_m135[i].gen << 20) | (unsigned long long)(i + 1);
}

static m135_slot *m135_resolve(unsigned long long h) {
    if (!h) return 0;
    unsigned long long slot = h & 0xFFFFFULL;
    unsigned long long gen = h >> 20;
    if (slot == 0 || slot > M135_SLOTS) return 0;
    m135_slot *s = &g_m135[slot - 1];
    if (!s->blob || s->gen != gen) return 0;
    return s;
}

unsigned long long bb_m135_reg_find(unsigned long long key) {
    int i;
    if (!key) return 0;
    for (i = 0; i < M135_SLOTS; i++) {
        if (g_m135[i].blob && g_m135[i].key == key) {
            g_m135[i].refcount++;
            return m135_cookie(i);
        }
    }
    return 0;
}

unsigned long long bb_m135_reg_install(unsigned long long key, const char *blob, size_t len) {
    int i;
    if (!key) return 0;
    for (i = 0; i < M135_SLOTS; i++) {
        if (g_m135[i].blob && g_m135[i].key == key) {
            g_m135[i].refcount++;
            return m135_cookie(i);
        }
    }
    for (i = 0; i < M135_SLOTS; i++) {
        if (!g_m135[i].blob) {
            void *p = malloc(len ? len : 1);
            if (!p) return 0;
            memcpy(p, blob, len);
            g_m135[i].blob = p;
            g_m135[i].len = (unsigned long long)len;
            g_m135[i].key = key;
            g_m135[i].gen++;
            g_m135[i].refcount = 1;
            return m135_cookie(i);
        }
    }
    return 0;
}

unsigned long long bb_m135_reg_len(unsigned long long h) {
    m135_slot *s = m135_resolve(h);
    return s ? s->len : 0;
}

unsigned long long bb_m135_reg_copy(unsigned long long h, char *out, size_t cap) {
    m135_slot *s = m135_resolve(h);
    if (!s) return 0;
    unsigned long long n = s->len;
    if (cap < n) n = (unsigned long long)cap;
    memcpy(out, s->blob, (size_t)n);
    return s->len;
}

void bb_m135_reg_close(unsigned long long h) {
    m135_slot *s = m135_resolve(h);
    if (!s) return;
    if (s->refcount > 0) s->refcount--;
    if (s->refcount == 0) {
        int i = (int)((h & 0xFFFFFULL) - 1);
        free(s->blob);
        g_m135[i].blob = 0;
        g_m135[i].len = 0;
        g_m135[i].key = 0;
        g_m135[i].gen++;
    }
}