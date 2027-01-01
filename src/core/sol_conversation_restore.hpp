#pragma once
#include <array>
#include <bit>
#include <cstdint>
#include <span>
#ifdef BLOOD_SOL_CONV_RESTORE
namespace basalt::core::sol_restore {
enum Op : uint64_t { CutPlan, Extents, QueueBytes, Range, BlockTail, Count };
enum class Status : uint64_t { Ok, Shape, Bounds, Numeric, Unknown, Unavailable };
bool enabled() noexcept;
Status run(std::span<const uint64_t> in, std::span<uint64_t> out, std::span<const uint8_t> payload = {}) noexcept;
void consumed(Op op) noexcept;
uint64_t calls(Op op) noexcept;
}
#endif
