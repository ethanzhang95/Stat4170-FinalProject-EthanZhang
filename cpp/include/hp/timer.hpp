// Cycle-counter timer for the replay (plan v10, Section 5.1).
//
//   x86-64:  lfence; rdtscp (about 10 to 20 ns per read, sub-ns resolution). Used for official numbers.
//   macOS:   mach_absolute_time (24 MHz on Apple Silicon, so about 42 ns resolution). Development only.
// Ticks are converted to ns with a factor calibrated against steady_clock. The timer's own overhead
// (an empty timed region) is measured once and subtracted by the caller.
#pragma once
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <vector>

#if defined(__x86_64__)
#include <x86intrin.h>
#elif defined(__APPLE__)
#include <mach/mach_time.h>
#endif

namespace hp {

inline std::uint64_t ticks() noexcept {
#if defined(__x86_64__)
  unsigned aux;
  _mm_lfence();
  return __rdtscp(&aux);
#elif defined(__APPLE__)
  return mach_absolute_time();
#else
  return static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
#endif
}

struct TimerCal {
  double ns_per_tick = 1.0;
  double overhead_ns = 0.0;   // median of an empty timed region
};

inline TimerCal calibrate_timer() {
  TimerCal c;
  using clk = std::chrono::steady_clock;
  const auto w0 = clk::now();
  const std::uint64_t t0 = ticks();
  while (clk::now() - w0 < std::chrono::milliseconds(200)) {
  }
  const std::uint64_t t1 = ticks();
  const auto w1 = clk::now();
  c.ns_per_tick = std::chrono::duration<double, std::nano>(w1 - w0).count() / static_cast<double>(t1 - t0);
  std::vector<std::uint64_t> d(100000);
  for (auto& v : d) {
    const std::uint64_t a = ticks();
    const std::uint64_t b = ticks();
    v = b - a;
  }
  std::nth_element(d.begin(), d.begin() + d.size() / 2, d.end());
  c.overhead_ns = static_cast<double>(d[d.size() / 2]) * c.ns_per_tick;
  return c;
}

}  // namespace hp
