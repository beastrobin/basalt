#pragma once
#include <bit>
#include <cstdint>
#include <span>

#ifdef BLOOD_SOL_HOST_PLAN
namespace basalt::model::sol_plan {
enum Op : uint64_t { Read, Observe, Links, Batch, Device, Count };
enum class Status : uint64_t { Ok, Shape, Bounds, Numeric, Unknown, Unavailable };
inline uint64_t bits(double d) { return std::bit_cast<uint64_t>(d); }
inline double number(uint64_t v) { return std::bit_cast<double>(v); }
bool enabled() noexcept;
Status run(std::span<const uint64_t> in, std::span<uint64_t> out) noexcept;
void consumed(Op op) noexcept;
uint64_t calls(Op op) noexcept;
}
#endif
