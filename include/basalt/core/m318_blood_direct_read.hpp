// M318: Blood-backed FileReads direct-read piece-splitting plan + completion state transition. The
// pure-integer host state machine of FileReads::read_direct (src/core/file_reads.cpp:158-253): the per-blob
// piece splitting (each blob split at kPiece = 256 KiB boundaries, rounded out to whole kAlign pages when the
// file needs alignment; per piece the read offset, length, skip, copy, destination offset and whether it lands
// direct in its slot), the per-blob pending-piece count, and the completion transition (a completion that is ok
// and either lands a direct piece in full or delivers at least skip+copy bytes of a staged piece lands the
// piece; anything else -- a short read, a failed read, a direct piece that came up short -- retries through the
// file cache; a blob is complete only when all its pieces have landed, its ok the AND of its pieces'). C keeps
// the actual IO and the cursor ownership: platform::DirectFile submit_batch / wait, platform::pread_all (the
// file-cache retry), the staging memcpy, the stage_ buffer, the free_buf / active / in_flight / next / piece_of
// cursor arrays, the complete() atomic state store + condition_variable and the reader thread.
//
// Opt-in: BLOOD_M318_DIRECT_READ=1 (compile macro AND runtime env, both exactly 1; default dark). A Blood
// error, invalid result, native trap, or missing DLL fails closed to stock.
// The v2 loader is synchronized, typed, application-directory scoped and registers threads.
#pragma once

#include <cstdint>
#include <vector>

namespace basalt::core::m318 {

// One blob's read request: the file offset, the byte count and the destination's alignment (dst % kAlign).
enum class Status { Ok, Disabled, Unsupported, DllFail, ThreadFail, Trap, BloodErr, BadPlan, Exc };
Status last_status();

struct BlobIn {
    uint64_t off = 0;
    uint64_t bytes = 0;
    uint64_t dst_align = 0;
};

// One planned piece.
struct Piece {
    uint64_t from = 0;    // file offset of the read (aligned if the file needs it)
    uint64_t length = 0;  // length of the read
    uint64_t skip = 0;    // bytes of the read before the wanted ones
    uint64_t copy = 0;    // wanted bytes
    uint64_t dst_off = 0; // offset of the piece's destination within the blob
    uint64_t direct = 0;  // 1: lands in dst without a staging copy
    uint64_t blob = 0;    // the blob index
};

struct PlanResult {
    bool ok = false;
    uint64_t code = 0;
    uint64_t total_pieces = 0;
    std::vector<uint64_t> pending;  // per-blob pending-piece count
    std::vector<Piece> pieces;
};

struct StepResult {
    bool ok = false;
    uint64_t code = 0;
    uint64_t branch = 0;         // 0 direct landed / 1 staging copy / 2 file-cache retry
    uint64_t pending_after = 0;  // the blob's pending count after this step
    uint64_t blob_complete = 0;  // pending_after == 0 (the blob's last piece landed)
    uint64_t blob_ok_after = 0;  // the blob's ok after this step (AND of its pieces' success)
};

// Plan the piece layout for a batch of blobs.
bool direct_read_plan(const std::vector<BlobIn>& blobs, uint64_t k_align, uint64_t k_piece, bool aligned,
                      uint64_t k_depth, PlanResult& r);

// One completion's branch + the progress countdown + blob completion. mode 0 = a direct completion from
// DirectFile::wait; mode 1 = the file-cache retry landed (by_cache_ok is the pread result).
bool complete_step(uint64_t mode, uint64_t completion_ok, uint64_t completion_bytes, uint64_t piece_direct,
                   uint64_t piece_skip, uint64_t piece_copy, uint64_t piece_length, uint64_t pending_before,
                   uint64_t blob_ok_before, uint64_t by_cache_ok, StepResult& s);

// Runtime opt-in gate: reads BLOOD_M318_DIRECT_READ on every call (not a one-shot static).
bool blood_enabled();

// Success-only counter: incremented only when the Blood decision was consumed (ok).
std::uint64_t m318_calls();

}  // namespace basalt::core::m318
