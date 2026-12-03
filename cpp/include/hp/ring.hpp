// Fixed-capacity ring buffer addressed by monotonic 64-bit absolute indices (design doc 1.4).
//
// The Python feature code appends to ever-growing lists and keeps one read index per time window
// (fp, cp, op, rp in stream_features). Here each stream keeps one ring, items keep their absolute
// index forever (slot = index & (Cap - 1)), and each window keeps a cursor that only moves forward.
// The caller evicts up to the smallest cursor still in use. Overflow is a fatal error, never a
// silent overwrite, because a silently wrong feature is worse than a crash.
#pragma once
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace hp {

[[noreturn]] inline void fatal(const char* what) noexcept {
  std::fprintf(stderr, "hp fatal: %s\n", what);
  std::abort();
}

template <class T, std::size_t Cap>
class Ring {
  static_assert(std::has_single_bit(Cap), "capacity must be a power of two");

 public:
  void push(const T& v) noexcept {
    if (tail_ - head_ == Cap) [[unlikely]] fatal("ring overflow: a feature window holds more items than its capacity");
    buf_[tail_ & (Cap - 1)] = v;
    ++tail_;
  }
  // Item with absolute index i. Caller guarantees head() <= i < tail().
  const T& at(std::uint64_t i) const noexcept { return buf_[i & (Cap - 1)]; }
  const T& back() const noexcept { return at(tail_ - 1); }
  // Drop every item below absolute index i (i must not exceed any cursor still in use).
  void evict_to(std::uint64_t i) noexcept {
    if (i > head_) head_ = i;
  }
  std::uint64_t head() const noexcept { return head_; }
  std::uint64_t tail() const noexcept { return tail_; }
  std::uint64_t size() const noexcept { return tail_ - head_; }
  bool empty() const noexcept { return tail_ == head_; }
  static constexpr std::size_t capacity() noexcept { return Cap; }

 private:
  std::array<T, Cap> buf_{};
  std::uint64_t head_ = 0, tail_ = 0;   // live items are [head_, tail_)
};

}  // namespace hp
