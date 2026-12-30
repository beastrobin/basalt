/* Win32 transport only; Blood validates the pack and computes weight offsets. */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

uint64_t bb_pack_open(const char *path, uint64_t bytes) {
    if (!path || bytes == 0 || bytes >= 32767 || memchr(path, 0, (size_t)bytes)) return 0;
    int needed = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, (int)bytes, NULL, 0);
    if (needed <= 0) return 0;
    wchar_t *wide = calloc((size_t)needed + 1, sizeof(*wide));
    if (!wide) return 0;
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, (int)bytes, wide, needed) != needed) {
        free(wide);
        return 0;
    }
    HANDLE file = CreateFileW(wide, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                              FILE_FLAG_OPEN_REPARSE_POINT, NULL);
    free(wide);
    if (file == INVALID_HANDLE_VALUE) return 0;
    BY_HANDLE_FILE_INFORMATION info;
    if (GetFileType(file) != FILE_TYPE_DISK || !GetFileInformationByHandle(file, &info) ||
        (info.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT))) {
        CloseHandle(file);
        return 0;
    }
    return (uint64_t)(uintptr_t)file;
}

uint64_t bb_pack_size(uint64_t id) {
    LARGE_INTEGER size;
    return GetFileSizeEx((HANDLE)(uintptr_t)id, &size) && size.QuadPart >= 0 ? (uint64_t)size.QuadPart : 0;
}

int32_t bb_pack_read(uint64_t id, uint64_t offset, void *out, uint64_t bytes) {
    if (!out || bytes == 0 || bytes > 16 * 1024 * 1024ULL || offset > INT64_MAX) return -1;
    HANDLE file = (HANDLE)(uintptr_t)id;
    LARGE_INTEGER at;
    at.QuadPart = (int64_t)offset;
    DWORD got = 0;
    if (!SetFilePointerEx(file, at, NULL, FILE_BEGIN) ||
        !ReadFile(file, out, (DWORD)bytes, &got, NULL) || got != bytes) return -1;
    return 0;
}

int32_t bb_pack_close(uint64_t id) {
    return CloseHandle((HANDLE)(uintptr_t)id) ? 0 : -1;
}
