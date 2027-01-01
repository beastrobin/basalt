/* M175: raw OS syscalls for the Blood-native pack reader. All validation (UTF-8 path check,
   UTF-16LE encoding, length/NUL gates), read scheduling (offset-overflow guard, >16MiB chunking,
   short-read aggregation) and the BASALTMF header/section parse live in Blood (m175_pack.blood);
   this file is only the thin Win32 transport. Mirrors pack_file.c's acceptance exactly. */
#define _CRT_SECURE_NO_WARNINGS
#include <windows.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* wide: UTF-16LE code units (Blood-encoded), wide_len = unit count. CreateFileW + the same
   reparse-point / disk-type / directory guards bb_pack_open had. */
uint64_t bb_m175_open(const uint16_t *wide, uint64_t wide_len) {
    if (!wide || wide_len == 0 || wide_len >= 32767) return 0;
    HANDLE file = CreateFileW(wide, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                              FILE_FLAG_OPEN_REPARSE_POINT, NULL);
    if (file == INVALID_HANDLE_VALUE) return 0;
    BY_HANDLE_FILE_INFORMATION info;
    if (GetFileType(file) != FILE_TYPE_DISK || !GetFileInformationByHandle(file, &info) ||
        (info.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT))) {
        CloseHandle(file);
        return 0;
    }
    return (uint64_t)(uintptr_t)file;
}

uint64_t bb_m175_size(uint64_t id) {
    LARGE_INTEGER size;
    return GetFileSizeEx((HANDLE)(uintptr_t)id, &size) && size.QuadPart >= 0 ? (uint64_t)size.QuadPart : 0;
}

/* One raw ReadFile at offset. Returns the byte count actually read (>=0), or -1 on error.
   Blood loops this for chunking and short-read aggregation. */
int64_t bb_m175_read(uint64_t id, uint64_t offset, void *out, uint64_t bytes) {
    if (!out || bytes == 0 || bytes > 0xFFFFFFFFull || offset > (uint64_t)INT64_MAX) return -1;
    HANDLE file = (HANDLE)(uintptr_t)id;
    LARGE_INTEGER at;
    at.QuadPart = (int64_t)offset;
    DWORD got = 0;
    if (!SetFilePointerEx(file, at, NULL, FILE_BEGIN)) return -1;
    if (!ReadFile(file, out, (DWORD)bytes, &got, NULL)) return -1;
    return (int64_t)got;
}

int32_t bb_m175_close(uint64_t id) {
    return CloseHandle((HANDLE)(uintptr_t)id) ? 0 : -1;
}