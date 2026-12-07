// Waiting in bursts (plan v10, Section 4.3): one worker, first in, first out, simulated from
// measured times after the replay (the replay itself never sleeps).
//
// Event g arrives at a[g] (its exchange timestamp). The worker applies every event's feature update
// in order, taking f[g] ns. After finishing event g it predicts only if no later event has arrived
// yet, on the book after g, taking p[g] ns. Events that arrive during a prediction wait for it.
// So a slow model falls behind in bursts and skips predictions until it catches up.
//
// The network latency d is not part of this: every arrival would shift by the same amount, which
// doesn't change the queue, so d is added to the finish times later (in the scorer).
#pragma once
#include <cstdint>
#include <span>
#include <vector>

namespace hp {

struct QueueResult {
  std::vector<std::uint32_t> src;      // event whose book each prediction used, in time order
  std::vector<std::int64_t> done;      // when that prediction finished (ns, without d)
  std::int64_t max_lag_ns = 0;         // largest delay between an event's arrival and its feature update finishing
};

inline QueueResult simulate_queue(std::span<const std::int64_t> a, std::span<const float> f, std::span<const float> p) {
  QueueResult q;
  q.src.reserve(a.size());
  q.done.reserve(a.size());
  double now = 0.0;   // ns; double keeps sub-ns service times without drift over a day
  for (std::size_t g = 0; g < a.size(); ++g) {
    const double arrive = static_cast<double>(a[g]);
    if (now < arrive) now = arrive;
    now += f[g];
    const auto lag = static_cast<std::int64_t>(now - arrive);
    if (lag > q.max_lag_ns) q.max_lag_ns = lag;
    const bool caught_up = g + 1 == a.size() || static_cast<double>(a[g + 1]) > now;
    if (!caught_up) continue;
    now += p[g];
    q.src.push_back(static_cast<std::uint32_t>(g));
    q.done.push_back(static_cast<std::int64_t>(now + 0.5));
  }
  return q;
}

}  // namespace hp
