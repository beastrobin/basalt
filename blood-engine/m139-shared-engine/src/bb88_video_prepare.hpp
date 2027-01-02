#pragma once
// Private CPU preparation protocol for a compressed inline MP4. This is
// not a public inference ABI. The device worker must never decode compressed
// untrusted media in its GPU-owning process.
#include <atomic>
#include <functional>
#include <cstdint>
#include <string>
#include <vector>

namespace bb88_video_prepare {
constexpr uint32_t version=1, req_magic=0x31515056, rep_magic=0x31525056;
constexpr uint32_t max_input=337500, max_frames=16, max_rows=1024;
enum Status : uint32_t { Ok=0, Invalid=1, Decoder=2, Bounds=3, Worker=4, Timeout=5, Cancelled=6 };
struct Request {
    uint32_t magic=req_magic, ver=version, bytes=0, frames=0, rows=0, reserved=0;
    double fps=0;
};
struct Reply {
    uint32_t magic=rep_magic, ver=version, status=Worker, samples=0, groups=0,
             width=0, height=0, rows_per_group=0, total=0, reserved=0;
    uint64_t patch_count=0;
    double fps=0;
};
static_assert(sizeof(Request)==32 && sizeof(Reply)==56);
struct Prepared {
    Reply header{};
    std::vector<int64_t> indices;
    std::vector<double> times;
    std::vector<float> patches;
};
bool request_ok(const Request& r);
bool valid(const Request& r,const Prepared& p);
#if defined(_WIN32)
// The actual parent owns the private scratch, contains the child BEFORE
// execution, and owns all pipe buffers. The exe and codec paths are deployment-owned,
// never a request field. Cancellation/timeout destroys the entire owned job.
Status run(const std::wstring& helper_exe,const std::wstring& codec_dir,const Request& req,const uint8_t* bytes,
           Prepared& out,const std::atomic<bool>& cancel,uint32_t timeout_ms=20000,const std::function<bool()>& disconnected={});
int child_stdio(const std::wstring& scratch);
#endif
}
