#pragma once
#include <bit>
#include <cstdint>

inline constexpr std::size_t align_up(std::size_t size, std::size_t alignment) {
  return (size + alignment - 1) & ~(alignment - 1);
}

inline constexpr void *align_up(void *ptr, std::size_t alignment) {
  return std::bit_cast<void *>(
      align_up(std::bit_cast<std::size_t>(ptr), alignment));
}
