#include "conversation_restore_plan.hpp"
#include "sol_conversation_restore.hpp"
#include <climits>

namespace basalt::core::conversation_store_format {
namespace {
constexpr uint64_t max_i64 = (uint64_t) std::numeric_limits<int64_t>::max();
}
Cut restore_cut(const std::vector<int64_t>& checks, int64_t tokens) {
#ifdef BLOOD_SOL_CONV_RESTORE
    if (sol_restore::enabled() && checks.size() <= (size_t) INT_MAX) {
        const uint64_t in[] = {sol_restore::CutPlan, (uint64_t) tokens, checks.size()};
        uint64_t out[2]{};
        const auto data = std::span(reinterpret_cast<const uint8_t*>(checks.data()), checks.size() * sizeof(int64_t));
        if (sol_restore::run(in, out, data) == sol_restore::Status::Ok &&
            (out[0] == UINT64_MAX || out[0] < checks.size()) &&
            (out[1] == UINT64_MAX || out[1] < checks.size())) {
            sol_restore::consumed(sol_restore::CutPlan);
            return {out[0] == UINT64_MAX ? -1 : (int) out[0], out[1] == UINT64_MAX ? -1 : (int) out[1]};
        }
    }
#endif
    return plan_cut(checks, tokens);
}

bool restore_extents(int64_t tokens, int64_t page, int64_t row_cells, bool pooled, int64_t& cells, int64_t& rows) {
#ifdef BLOOD_SOL_CONV_RESTORE
    if (sol_restore::enabled()) {
        const uint64_t in[] = {sol_restore::Extents, (uint64_t) tokens, (uint64_t) page, (uint64_t) row_cells, pooled};
        uint64_t out[2]{};
        if (sol_restore::run(in, out) == sol_restore::Status::Ok && out[0] <= max_i64 && out[1] <= max_i64) {
            cells = (int64_t) out[0]; rows = (int64_t) out[1];
            sol_restore::consumed(sol_restore::Extents);
            return true;
        }
    }
#endif
    if (tokens < 0 || row_cells <= 0 || (page > 0 && tokens > INT64_MAX - (page - 1)) ||
        (pooled && tokens / row_cells == INT64_MAX)) return false;
    cells = page > 0 ? (tokens + (page - 1)) / page * page : 0;
    rows = pooled ? tokens / row_cells + 1 : 0;
    return true;
}

bool restore_queue_bytes(uint32_t kind, uint64_t stored, int64_t stored_cells, int64_t stored_rows,
                         int64_t cells, int64_t rows, uint64_t& bytes) {
#ifdef BLOOD_SOL_CONV_RESTORE
    if (sol_restore::enabled()) {
        const uint64_t in[] = {sol_restore::QueueBytes, kind, stored, (uint64_t) stored_cells,
                               (uint64_t) stored_rows, (uint64_t) cells, (uint64_t) rows};
        uint64_t out{};
        if (sol_restore::run(in, std::span(&out, 1)) == sol_restore::Status::Ok && out <= stored) {
            bytes = out;
            sol_restore::consumed(sol_restore::QueueBytes);
            return true;
        }
    }
#endif
    if (kind == kPooled) {
        if (stored_rows <= 0 || rows <= 0) { bytes = 0; return true; }
        return mul_u64(stored / (uint64_t) stored_rows, (uint64_t) rows, bytes) && bytes <= stored;
    }
    if (stored_cells <= 0) { bytes = 0; return true; }
    return cells >= 0 && mul_u64(stored / (uint64_t) stored_cells, (uint64_t) cells, bytes) && bytes <= stored;
}

bool restore_range(int64_t from, int64_t to, uint64_t unit, uint64_t section_bytes, uint64_t total,
                   uint64_t covered, uint64_t& base, uint64_t& need, uint64_t& next) {
#ifdef BLOOD_SOL_CONV_RESTORE
    if (sol_restore::enabled()) {
        const uint64_t in[] = {sol_restore::Range, (uint64_t) from, (uint64_t) to, unit, section_bytes, total, covered};
        uint64_t out[3]{};
        if (sol_restore::run(in, out) == sol_restore::Status::Ok && out[0] <= total &&
            out[1] <= section_bytes && out[1] <= total - out[0] && out[2] <= total &&
            covered <= out[2] && out[2] - covered == out[1]) {
            base = out[0]; need = out[1]; next = out[2];
            sol_restore::consumed(sol_restore::Range);
            return true;
        }
    }
#endif
    if (to <= from || unit == 0) { base = need = 0; next = covered; return true; }
    if (from < 0 || !mul_u64((uint64_t) (to - from), unit, need) ||
        !mul_u64((uint64_t) from, unit, base) || need > section_bytes ||
        base > total || need > total - base || !add_u64(covered, need, next) || next > total) return false;
    return true;
}

bool restore_block_tail(int64_t blocks, int64_t block_cells, int64_t row_cells, size_t refs,
                        int64_t ids, size_t all_ids, int64_t& tail) {
#ifdef BLOOD_SOL_CONV_RESTORE
    if (sol_restore::enabled()) {
        const uint64_t in[] = {sol_restore::BlockTail, (uint64_t) blocks, (uint64_t) block_cells, (uint64_t) row_cells,
                               refs, (uint64_t) ids, all_ids};
        uint64_t out{};
        if (sol_restore::run(in, std::span(&out, 1)) == sol_restore::Status::Ok && out <= max_i64) {
            tail = (int64_t) out;
            sol_restore::consumed(sol_restore::BlockTail);
            return true;
        }
    }
#endif
    if (blocks > 0 && (block_cells <= 0 || row_cells <= 0 || block_cells % row_cells != 0 ||
        refs != (uint64_t) blocks || blocks > INT64_MAX / block_cells)) return false;
    tail = blocks > 0 ? blocks * block_cells : 0;
    return tail <= ids && (size_t) ids == all_ids;
}
}
