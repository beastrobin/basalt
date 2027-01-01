#pragma once
#include "conversation_store_format.hpp"

namespace basalt::core::conversation_store_format {

Cut restore_cut(const std::vector<int64_t>& checks, int64_t tokens);
bool restore_extents(int64_t tokens, int64_t page, int64_t row_cells, bool pooled, int64_t& cells, int64_t& rows);
bool restore_queue_bytes(uint32_t kind, uint64_t stored, int64_t stored_cells, int64_t stored_rows,
                         int64_t cells, int64_t rows, uint64_t& bytes);
bool restore_range(int64_t from, int64_t to, uint64_t unit, uint64_t section_bytes, uint64_t total,
                   uint64_t covered, uint64_t& base, uint64_t& need, uint64_t& next);
bool restore_block_tail(int64_t blocks, int64_t block_cells, int64_t row_cells, size_t refs,
                        int64_t ids, size_t all_ids, int64_t& tail);

}
