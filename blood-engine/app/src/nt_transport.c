/* M133 CP2: the minimal Winsock residual of the Blood-native transport. Raw socket ops only -
 * every HTTP semantic (request line, headers, Content-Length, routing, SSE framing, keep-alive,
 * the byte-level UTF-8 chunk splits) lives in Blood (app/src/native_transport.blood +
 * m133-transport/m133_main.blood). Bind stays strictly 127.0.0.1. */
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <windows.h>
#include <stdint.h>
#include <limits.h>
#include <string.h>
#include <stdlib.h>

/* M136 API-key auth decision, parked in C as a temporary host-language boundary: the Blood-side
 * env-read/compare sequence is unreliable under --release --opt 1, so the whole decision (getenv +
 * header-span parse + Bearer strip + exact-length constant-time compare) is one C call. Stock
 * semantics (M309 rule): unset or empty configured key disables auth; a nonempty Authorization
 * header (bare or case-insensitive Bearer) is preferred over x-api-key; duplicate auth headers,
 * control bytes inside a credential and an oversized configured key are refused. */

/* case-insensitive match of a lowercase name at raw[pos] */
static int nt_auth_ci(const uint8_t *raw, uint64_t pos, const uint8_t *name, uint64_t n) {
    for (uint64_t k = 0; k < n; k++) {
        uint8_t a = raw[pos + k];
        uint8_t b = name[k];
        uint8_t aa = (a >= 65u && a <= 90u) ? (uint8_t)(a + 32u) : a;
        uint8_t bb = (b >= 65u && b <= 90u) ? (uint8_t)(b + 32u) : b;
        if (aa != bb) return 0;
    }
    return 1;
}

/* Extract a header's value span from raw[0..hlen]. Returns 1 found (*pfrom/*pto set),
 * 0 absent, -1 malformed (bad CRLF, bare LF, NUL, control byte in the credential, duplicate). */
static int64_t nt_auth_span_c(const uint8_t *raw, uint64_t hlen, const uint8_t *name, uint64_t n,
                              uint64_t *pfrom, uint64_t *pto) {
    uint64_t pos = 0, from = 0, to = 0;
    int first = 1, found = 0;
    while (pos < hlen) {
        uint64_t end = pos;
        while (end < hlen) {
            uint8_t c = raw[end];
            if (c == 13u) {
                if (end + 1u >= hlen || raw[end + 1u] != 10u) return -1;
                break;
            }
            if (c == 10u || c == 0u) return -1;
            end += 1u;
        }
        /* The first line is the request line, not a header. */
        if (!first && end - pos > n && raw[pos + n] == 58u && nt_auth_ci(raw, pos, name, n)) {
            if (found) return -1; /* two copies of an auth header: refuse */
            from = pos + n + 1u;
            while (from < end && (raw[from] == 32u || raw[from] == 9u)) from += 1u;
            for (uint64_t i = from; i < end; i++) {
                uint8_t c = raw[i];
                if (c < 32u || c == 127u) return -1;
            }
            to = end;
            found = 1;
        }
        first = 0;
        if (end == hlen) break;
        pos = end + 2u;
    }
    if (found) { *pfrom = from; *pto = to; return 1; }
    *pfrom = 0; *pto = 0; return 0;
}

/* Returns 1 = auth OK (no/empty configured key, or the presented key matches), 0 = refuse.
 * raw = request buffer, raw_len = its length, hlen = header end offset,
 * key_name = the configured-key env var name. */
int32_t nt_auth_decide(const uint8_t *raw, uint64_t raw_len, uint64_t hlen,
                       const uint8_t *key_name, uint64_t key_name_len) {
    if (raw == 0 || key_name == 0 || key_name_len == 0 || key_name_len >= 512) return 0;
    if (hlen > raw_len) return 0;
    char kname[512];
    memcpy(kname, key_name, (size_t)key_name_len); kname[key_name_len] = 0;
    const char *v = getenv(kname);
    if (v == 0) return 1;                       /* unset -> auth disabled (stock rule) */
    uint64_t n = (uint64_t)strlen(v);
    if (n == 0) return 1;                       /* deliberately empty -> disabled */
    if (n > 1024) return 0;                     /* oversized configured key -> refuse */
    const uint8_t *key = (const uint8_t *)v;
    uint64_t kl = n;

    static const uint8_t nm_auth[]   = { 'a','u','t','h','o','r','i','z','a','t','i','o','n' };
    static const uint8_t nm_xkey[]   = { 'x','-','a','p','i','-','k','e','y' };
    static const uint8_t nm_bearer[] = { 'b','e','a','r','e','r',' ' };

    uint64_t avs = 0, ae = 0, xs = 0, xe = 0;
    int64_t ac = nt_auth_span_c(raw, hlen, nm_auth, sizeof(nm_auth), &avs, &ae);
    int64_t xc = nt_auth_span_c(raw, hlen, nm_xkey, sizeof(nm_xkey), &xs, &xe);
    if (ac < 0 || xc < 0) return 0;
    uint64_t from = 0, to = 0;
    /* Stock preference: nonempty Authorization (bare or Bearer) precedes x-api-key. */
    if (ac == 1 && ae > avs) {
        from = avs; to = ae;
        if (to - from >= 7u && nt_auth_ci(raw, from, nm_bearer, 7u)) from += 7u;
    } else if (xc == 1 && xe > xs) {
        from = xs; to = xe;
    } else {
        return 0;
    }
    if (to - from != kl) return 0;
    uint8_t diff = 0;
    for (uint64_t i = 0; i < kl; i++) diff |= (uint8_t)(raw[from + i] ^ key[i]);
    return diff == 0 ? 1 : 0;
}

/* M136 auth policy in Blood (default; BLOOD_M89_BLOOD_AUTH=*** drops back to the whole-decision
 * nt_auth_decide) - Blood picks the presented-credential
 * candidate span with its own header scan (duplicate refusal, control-byte refusal and the stock
 * Authorization-over-x-api-key preference included) and passes it here; this primitive only reads
 * the configured key and runs the stock fixed rules. Returns 1 = exact match, 0 = refuse (no
 * candidate, oversized configured key, length mismatch or mismatched bytes), 2 = auth disabled
 * (configured key unset or empty - allow regardless of the candidate). The configured key never
 * crosses into Blood and nothing is logged. from == UINT64_MAX is the no-candidate sentinel. */
int32_t nt_auth_check(const uint8_t *raw, uint64_t raw_len, uint64_t hlen, uint64_t from, uint64_t to,
                      const uint8_t *key_name, uint64_t key_name_len) {
    if (raw == 0 || key_name == 0 || key_name_len == 0 || key_name_len >= 512) return 0;
    if (hlen > raw_len) return 0;
    char kname[512];
    memcpy(kname, key_name, (size_t)key_name_len); kname[key_name_len] = 0;
    const char *v = getenv(kname);
    if (v == 0) return 2;                        /* unset -> auth disabled (stock rule) */
    uint64_t n = (uint64_t)strlen(v);
    if (n == 0) return 2;                        /* deliberately empty -> disabled */
    if (n > 1024) return 0;                      /* oversized configured key -> refuse */
    if (from == UINT64_MAX) return 0;            /* no candidate (absent, empty, duplicate, control byte) */
    if (from > to || to > hlen) return 0;
    const uint8_t *key = (const uint8_t *)v;
    uint64_t kl = n;
    if (to - from != kl) return 0;
    uint8_t diff = 0;
    for (uint64_t i = 0; i < kl; i++) diff |= (uint8_t)(raw[from + i] ^ key[i]);
    return diff == 0 ? 1 : 0;
}

static int nt_wsa_done = 0;

uint64_t nt_listen(uint32_t port) {
    if (!nt_wsa_done) {
        WSADATA w;
        if (WSAStartup(MAKEWORD(2, 2), &w) != 0) return 0;
        nt_wsa_done = 1;
    }
    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) return 0;
    BOOL yes = TRUE;
    struct sockaddr_in a;
    memset(&a, 0, sizeof(a));
    a.sin_family = AF_INET;
    a.sin_port = htons((unsigned short)port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    setsockopt(s, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, (const char*)&yes, sizeof(yes));
    if (bind(s, (struct sockaddr*)&a, sizeof(a)) || listen(s, 16)) {
        closesocket(s);
        return 0;
    }
    return (uint64_t)(uintptr_t)s;
}

uint64_t nt_port(uint64_t server) {
    struct sockaddr_in a;
    memset(&a, 0, sizeof(a));
    int len = sizeof(a);
    if (getsockname((SOCKET)(uintptr_t)server, (struct sockaddr*)&a, &len)) return 0;
    return (uint64_t)ntohs(a.sin_port);
}

/* 0 = fail, UINT64_MAX = wait expired, otherwise an accepted socket (nonblocking + NODELAY). */
uint64_t nt_accept(uint64_t server, uint32_t timeout_ms) {
    SOCKET s = (SOCKET)(uintptr_t)server;
    fd_set fds;
    FD_ZERO(&fds);
    FD_SET(s, &fds);
    struct timeval tv;
    tv.tv_sec = (long)(timeout_ms / 1000);
    tv.tv_usec = (long)((timeout_ms % 1000) * 1000);
    int ready = select(0, &fds, NULL, NULL, timeout_ms == 0 ? NULL : &tv);
    if (ready == 0) return UINT64_MAX;
    if (ready < 0) return 0;
    SOCKET c = accept(s, NULL, NULL);
    if (c == INVALID_SOCKET) return 0;
    u_long nonblocking = 1;
    BOOL yes = TRUE;
    if (ioctlsocket(c, FIONBIO, &nonblocking) != 0) { closesocket(c); return 0; }
    setsockopt(c, IPPROTO_TCP, TCP_NODELAY, (const char*)&yes, sizeof(yes));
    return (uint64_t)(uintptr_t)c;
}

/* >0 bytes read, 0 = peer closed (EOF), -1 = error or wait expired. */
int64_t nt_recv(uint64_t client, uint8_t *buf, uint64_t cap, uint32_t timeout_ms) {
    SOCKET s = (SOCKET)(uintptr_t)client;
    if (!buf || cap == 0) return -1;
    fd_set fds;
    FD_ZERO(&fds);
    FD_SET(s, &fds);
    struct timeval tv;
    tv.tv_sec = (long)(timeout_ms / 1000);
    tv.tv_usec = (long)((timeout_ms % 1000) * 1000);
    int ready = select(0, &fds, NULL, NULL, timeout_ms == 0 ? NULL : &tv);
    if (ready <= 0) return -1;
    int n = recv(s, (char*)buf, (int)cap, 0);
    if (n == 0) return 0;
    if (n == SOCKET_ERROR) return -1;
    return n;
}

/* Nonblocking accepted sockets only. -2 means no data yet, not a timeout. */
int64_t nt_recv_ready(uint64_t client, uint8_t *buf, uint64_t cap) {
    if (!buf || !cap || cap > INT_MAX) return -1;
    int n = recv((SOCKET)(uintptr_t)client, (char*)buf, (int)cap, 0);
    if (n != SOCKET_ERROR) return n;
    return WSAGetLastError() == WSAEWOULDBLOCK ? -2 : -1;
}
void nt_abort(uint64_t client) { closesocket((SOCKET)(uintptr_t)client); }
void nt_intake_wait(void) { Sleep(1); }

/* 1 = all sent, 0 = reset/failed/wait expired. */
int32_t nt_send(uint64_t client, const uint8_t *data, uint64_t len, uint32_t timeout_ms) {
    SOCKET s = (SOCKET)(uintptr_t)client;
    if (!data && len) return 0;
    uint64_t deadline = GetTickCount64() + timeout_ms;
    while (len) {
        uint64_t now = GetTickCount64();
        if (now >= deadline) return 0;
        fd_set fds;
        FD_ZERO(&fds);
        FD_SET(s, &fds);
        struct timeval tv;
        long left = (long)(deadline - now);
        tv.tv_sec = left / 1000;
        tv.tv_usec = (left % 1000) * 1000;
        if (select(0, NULL, &fds, NULL, &tv) <= 0) return 0;
        int chunk = len > 16384 ? 16384 : (int)len;
        int sent = send(s, (const char*)data, chunk, 0);
        if (sent <= 0) return 0;
        data += sent;
        len -= (size_t)sent;
    }
    return 1;
}

/* Finish, drain a bounded amount (so Windows does not reset an ordinary error reply), close. */
void nt_close(uint64_t client) {
    SOCKET s = (SOCKET)(uintptr_t)client;
    shutdown(s, SD_SEND);
    char scratch[512];
    uint64_t deadline = GetTickCount64() + 75;
    size_t got = 0;
    while (got < 32768) {
        uint64_t now = GetTickCount64();
        if (now >= deadline) break;
        fd_set fds;
        FD_ZERO(&fds);
        FD_SET(s, &fds);
        struct timeval tv;
        long left = (long)(deadline - now);
        tv.tv_sec = left / 1000;
        tv.tv_usec = (left % 1000) * 1000;
        if (select(0, &fds, NULL, NULL, &tv) <= 0) break;
        int n = recv(s, scratch, sizeof(scratch), 0);
        if (n <= 0) break;
        got += (size_t)n;
    }
    closesocket(s);
}

uint64_t nt_now_ms(void) { return GetTickCount64(); }

/* 1 = connected (including pending input); 0 = EOF or socket error. */
int32_t nt_connected(uint64_t client) {
    char byte;
    int n = recv((SOCKET)(uintptr_t)client, &byte, 1, MSG_PEEK);
    return n > 0 || (n == SOCKET_ERROR && WSAGetLastError() == WSAEWOULDBLOCK);
}

/* M141: set a process env var (the config route injects BLOOD_M89_PORT / BLOOD_M126_CHAT_CONTEXT
 * before the serve arm reads them). NUL-terminated copies; 1 on success. */
int32_t nt_set_env(const char *key, uint64_t klen, const char *value, uint64_t vlen) {
    if (key == 0 || value == 0 || klen == 0 || klen >= 512 || vlen >= 512) return 0;
    char k[512], v[512];
    memcpy(k, key, (size_t)klen); k[klen] = 0;
    memcpy(v, value, (size_t)vlen); v[vlen] = 0;
    return SetEnvironmentVariableA(k, v) ? 1 : 0;
}

/* M309/M311: read a process env var RAW (getenv), working around the Blood std.sys.Env.var /
 * std.os.env builtin that truncates the value at the first '-' (e.g. "sk-test123" -> "sk-").
 * Returns the full value length (copies up to cap bytes into out). Return codes (M311/Astra):
 *   -2 = a parameter error (null/empty/oversize key) - the caller must FAIL CLOSED, never treat it
 *        as "auth disabled";
 *   -1 = the variable is unset (getenv NULL) - the stock rule lets an unset key disable the check;
 *   >=0 = the value's byte length (may exceed cap; the caller rejects an oversized configured key).
 * NOTE: getenv reads the C runtime environment, which is a snapshot taken at process start; a later
 * SetEnvironmentVariableA (nt_set_env) may not be visible here. The auth key is set in the process
 * environment before launch, so getenv sees it. */
int64_t nt_get_env(const uint8_t *key, uint64_t klen, uint8_t *out, uint64_t cap) {
    if (key == 0 || klen == 0 || klen >= 512 || out == 0 || cap == 0) return -2;
    char k[512];
    memcpy(k, key, (size_t)klen); k[klen] = 0;
    const char *v = getenv(k);
    if (v == 0) return -1;
    uint64_t n = (uint64_t)strlen(v);
    if (out != 0 && cap > 0) {
        uint64_t c = n < cap ? n : cap;
        memcpy(out, v, (size_t)c);
    }
    return (int64_t)n;
}

uint64_t nt_epoch(void) {
    FILETIME now;
    ULARGE_INTEGER t;
    GetSystemTimeAsFileTime(&now);
    t.LowPart = now.dwLowDateTime;
    t.HighPart = now.dwHighDateTime;
    return (t.QuadPart - 116444736000000000ULL) / 10000000ULL;
}