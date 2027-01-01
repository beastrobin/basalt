#pragma once
#include <array>
#include <bit>
#include <cstdint>
#include <span>
#ifdef BLOOD_SOL_PLATFORM_MEMORY
namespace basalt::platform::sol_mem {
enum Op : uint64_t { Arc, Meminfo, V2, V1, Available, Host, Account, Commit, Usable, Count };
enum class Status : uint64_t { Ok, Shape, Bounds, Numeric, Unknown, Unavailable };
bool enabled() noexcept;
Status run(std::span<const uint64_t> in, std::span<uint64_t> out, std::span<const uint8_t> payload = {}) noexcept;
void consumed(Op op) noexcept;
uint64_t calls(Op op) noexcept;
}
#endif
