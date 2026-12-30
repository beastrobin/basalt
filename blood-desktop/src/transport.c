#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <windows.h>
#include <stdint.h>
#include <wchar.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DESKTOP_MAX_HEADER 8192
// M96: the raw fixture arm posts large id payloads (the 64k prefill is ~466 KB of JSON integer
// ids), so the body ceiling is raised to 512 KB. Chat bodies stay small; this only widens the cap.
#define DESKTOP_MAX_BODY 524288
#define DESKTOP_PORT 18850
#define DESKTOP_ORIGIN "http://127.0.0.1:18850"
#define DESKTOP_HOST "127.0.0.1:18850"

// The desktop port defaults to 18850. BLOOD_DESKTOP_PORT can override it with an integer
// in [1024,65535], including a dedicated test loopback port. An invalid
// value is rejected (bb_desktop_listen returns 0 and the service fails loudly). Bind stays strictly
// 127.0.0.1 (INADDR_LOOPBACK). The expected Host/Origin headers follow the resolved port.
static int desktop_port = DESKTOP_PORT;

static int desktop_resolve_port(void) {
    const char* e = getenv("BLOOD_DESKTOP_PORT");
    if (!e || *e == '\0') return DESKTOP_PORT;
    char* end = NULL;
    long p = strtol(e, &end, 10);
    if (end == e || *end != '\0' || p < 1024 || p > 65535) {
        fprintf(stderr, "m85: BLOOD_DESKTOP_PORT=\"%s\" invalid (need an integer 1024-65535)\n", e);
        return -1;
    }
    return (int)p;
}

static int desktop_check_host(const char* value, size_t n) {
    char exp[64];
    int el = snprintf(exp, sizeof exp, "127.0.0.1:%d", desktop_port);
    return el > 0 && n == (size_t)el && memcmp(value, exp, n) == 0;
}

static int desktop_check_origin(const char* value, size_t n) {
    char exp[80];
    int el = snprintf(exp, sizeof exp, "http://127.0.0.1:%d", desktop_port);
    return el > 0 && n == (size_t)el && memcmp(value, exp, n) == 0;
}

static int desktop_can_io(SOCKET s, int write, uint64_t deadline) {
    uint64_t now = GetTickCount64();
    if (now >= deadline) return 0;
    const long left = (long)(deadline - now);
    struct timeval timeout = { left / 1000, (left % 1000) * 1000 };
    fd_set fds;
    FD_ZERO(&fds);
    FD_SET(s, &fds);
    return select(0, write ? NULL : &fds, write ? &fds : NULL, NULL, &timeout) > 0;
}

uint64_t bb_desktop_listen(void) {
    const int port = desktop_resolve_port();
    if (port < 0) return 0;   // an invalid BLOOD_DESKTOP_PORT is rejected: the service fails loudly
    desktop_port = port;
    WSADATA w;
    if (WSAStartup(MAKEWORD(2, 2), &w) != 0) return 0;
    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) return 0;
    BOOL yes = TRUE;
    struct sockaddr_in a = {0};
    a.sin_family = AF_INET;
    a.sin_port = htons((unsigned short)port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (setsockopt(s, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, (char*)&yes, sizeof(yes)) ||
        bind(s,(struct sockaddr*)&a,sizeof(a)) || listen(s,4)) {
        closesocket(s);
        return 0;
    }
    return s;
}

uint64_t bb_desktop_accept(uint64_t parent) {
    SOCKET s = accept((SOCKET)parent,NULL,NULL);
    if (s == INVALID_SOCKET) return 0;
    u_long nonblocking = 1;
    BOOL yes = TRUE;
    if (ioctlsocket(s, FIONBIO, &nonblocking) ||
        setsockopt(s, IPPROTO_TCP, TCP_NODELAY, (char*)&yes, sizeof(yes))) {
        closesocket(s);
        return 0;
    }
    return s;
}

/* Return 0 on peer close, negative protocol status on framing error. */
static int desktop_frame_size(const char *data, const char *end, size_t *body) {
    const char *start = strstr(data,"\r\n");
    if (!start || start > end) return -400;
    start += 2;
    unsigned hosts = 0, origins = 0, lengths = 0, json = 0;
    *body = 0;
    while (start < end) {
        const char *line = strstr(start,"\r\n");
        if (!line || line > end || *start <= ' ') return -400;
        const char *colon = memchr(start, ':', line - start);
        if (!colon) return -400;
        size_t name = colon - start;
        const char *value = colon + 1;
        while (value < line && (*value == ' ' || *value == '\t')) ++value;
        size_t n = line - value;
        if (name == 4 && !_strnicmp(start,"host",4)) {
            if (++hosts != 1 || !desktop_check_host(value, n)) return -400;
        } else if (name == 6 && !_strnicmp(start,"origin",6)) {
            if (++origins != 1 || !desktop_check_origin(value, n)) return -403;
        } else if (name == 17 && !_strnicmp(start,"transfer-encoding",17)) {
            return -400;
        } else if (name == 14 && !_strnicmp(start,"content-length",14)) {
            if (++lengths != 1 || n == 0 || n > 7) return -400;   // M96: up to 9999999 bytes (bounded request payload)
            for (size_t i=0;i<n;++i) {
                if (value[i]<'0'||value[i]>'9') return -400;
                *body = *body * 10 + (unsigned)(value[i]-'0');
            }
            if (*body > DESKTOP_MAX_BODY) return -413;
        } else if (name == 12 && !_strnicmp(start,"content-type",12)) {
            if (++json != 1 || n < 16 || _strnicmp(value,"application/json",16) ||
                (n > 16 && value[16] != ';')) return -415;
        } else if (name == 6 && !_strnicmp(start,"expect",6)) {
            return -417;
        }
        start = line + 2;
    }
    if (hosts != 1) return -400;
    if (*body && !json) return -415;
    if (!strncmp(data, "POST ", 5) && (origins != 1 || lengths != 1 || json != 1)) return -403; // all writes require this exact same origin and JSON
    return 1;
}

int32_t bb_desktop_read(uint64_t client, uint8_t *buffer, uint64_t capacity) {
    if (!buffer || capacity < DESKTOP_MAX_HEADER+DESKTOP_MAX_BODY+1) return -400;
    const SOCKET s = (SOCKET)client;
    const uint64_t deadline = GetTickCount64() + 1800;
    size_t used = 0, total = 0;
    while (desktop_can_io(s,0,deadline)) {
        const size_t limit = total ? total : (size_t)capacity-1;
        const int got = recv(s,(char*)buffer + used,(int)(limit-used),0);
        if (got <= 0) return 0;
        if (memchr(buffer + used,0,got)) return -400;
        used += got;
        buffer[used] = 0;
        if (!total) {
            const char *end = strstr((const char*)buffer,"\r\n\r\n");
            if (!end && used >= DESKTOP_MAX_HEADER) return -431;
            if (end) {
                const size_t header = end - (const char*)buffer + 4;
                size_t body = 0;
                if (header > DESKTOP_MAX_HEADER) return -431;
                const int valid = desktop_frame_size((const char*)buffer,end,&body);
                if (valid < 0) return valid;
                total = header + body;
                if (used > total) return -400;
            }
        }
        if (total && used == total) return (int32_t)total;
    }
    return -408;
}

int32_t bb_desktop_send(uint64_t client, const uint8_t *data, uint64_t n) {
    SOCKET s = (SOCKET)client;
    const uint64_t deadline = GetTickCount64() + 750;
    while (n && desktop_can_io(s,1,deadline)) {
        const int sent = send(s,(const char*)data,n>16384?16384:(int)n,0);
        if (sent <= 0) return 0;
        data += sent;
        n -= (size_t)sent;
    }
    return n == 0;
}

int32_t bb_desktop_connected(uint64_t client) {
    char byte;
    int n = recv((SOCKET)client,&byte,1,MSG_PEEK);
    // EOF, reset, or a second pipelined request ends this single-request connection.
    return n == SOCKET_ERROR && WSAGetLastError() == WSAEWOULDBLOCK;
}

uint64_t bb_desktop_epoch(void) {
    FILETIME now;
    ULARGE_INTEGER time;
    GetSystemTimeAsFileTime(&now);
    time.LowPart = now.dwLowDateTime;
    time.HighPart = now.dwHighDateTime;
    return (time.QuadPart - UINT64_C(116444736000000000)) / UINT64_C(10000000);
}

void bb_desktop_close(uint64_t client) {
    SOCKET sock = (SOCKET)client;
    // A rejecting response may leave inbound bytes queued. Finish the response, then
    // drain a small bounded amount so Windows does not reset an ordinary error reply.
    if (shutdown(sock, SD_SEND) == 0) {
        char scratch[512];
        uint64_t deadline = GetTickCount64() + 75;
        size_t received = 0;
        while (received < 32768 && desktop_can_io(sock, 0, deadline)) {
            int n = recv(sock, scratch, sizeof(scratch), 0);
            if (n <= 0) break;
            received += (size_t)n;
        }
    }
    closesocket(sock);
}

void bb_desktop_flush(void) {
    fflush(stdout);
}

uint64_t bb_desktop_monotonic_ms(void) {
    return GetTickCount64();
}

/* 0 = transport error; UINT64_MAX = wait expired; otherwise an accepted socket. */
uint64_t bb_desktop_accept_until(uint64_t parent, uint64_t deadline) {
    const uint64_t now = GetTickCount64();
    if (now >= deadline) return UINT64_MAX;
    const uint64_t remaining = deadline - now;
    if (remaining > 60000) return 0;
    const SOCKET server = (SOCKET)parent;
    const long ms = (long)remaining;
    struct timeval wait = { ms / 1000, (ms % 1000) * 1000 };
    fd_set readable;
    FD_ZERO(&readable);
    FD_SET(server, &readable);
    const int ready = select(0, &readable, NULL, NULL, &wait);
    if (ready == 0) return UINT64_MAX;
    if (ready < 0) return 0;
    return bb_desktop_accept(parent);
}
/* Embedded UI asset. The generated header contains the authored HTML as bytes. */
#include "ui_asset.h"
int32_t bb_desktop_send_ui(uint64_t client) {
    char header[512];
    int n=snprintf(header,sizeof header,"HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: %zu\r\nConnection: close\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nReferrer-Policy: no-referrer\r\nContent-Security-Policy: default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'\r\n\r\n",sizeof desktop_ui);
    return n>0 && n<(int)sizeof header && bb_desktop_send(client,(const uint8_t*)header,(size_t)n) &&
           bb_desktop_send(client,desktop_ui,sizeof desktop_ui);
}
uint64_t bb_desktop_port(void) { return (uint64_t)desktop_port; }
/* Use the installed Edge runtime in app mode; no external SDK or Python/Node runtime. */
int32_t bb_desktop_launch(void) {
    wchar_t pf[MAX_PATH], edge[MAX_PATH], cmd[2*MAX_PATH+200];
    DWORD n=GetEnvironmentVariableW(L"ProgramFiles(x86)",pf,MAX_PATH);
    if(!n||n>=MAX_PATH) n=GetEnvironmentVariableW(L"ProgramFiles",pf,MAX_PATH);
    if(!n||n>=MAX_PATH) return 0;
    _snwprintf_s(edge,MAX_PATH,_TRUNCATE,L"%ls\\Microsoft\\Edge\\Application\\msedge.exe",pf);
    if(GetFileAttributesW(edge)==INVALID_FILE_ATTRIBUTES) return 0;
    _snwprintf_s(cmd,sizeof cmd/sizeof cmd[0],_TRUNCATE,L"\"%ls\" --no-first-run --new-window --app=http://127.0.0.1:%d --window-size=1360,900",edge,desktop_port);
    STARTUPINFOW si={sizeof si}; PROCESS_INFORMATION pi={0};
    if(!CreateProcessW(edge,cmd,NULL,NULL,FALSE,0,NULL,NULL,&si,&pi)) return 0;
    CloseHandle(pi.hThread); CloseHandle(pi.hProcess); return 1;
}
