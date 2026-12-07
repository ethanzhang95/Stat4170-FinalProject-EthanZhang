// Hand-made traces for the burst queue (plan v10, Section 4.3).
#include <catch2/catch_test_macros.hpp>
#include <vector>

#include "hp/queue.hpp"

TEST_CASE("quiet market: every event gets its own prediction", "[queue]") {
  const std::vector<std::int64_t> a = {0, 1000, 2000};
  const std::vector<float> f = {10, 10, 10}, p = {50, 50, 50};
  const auto q = hp::simulate_queue(a, f, p);
  REQUIRE(q.src == std::vector<std::uint32_t>{0, 1, 2});
  CHECK(q.done == std::vector<std::int64_t>{60, 1060, 2060});
  CHECK(q.max_lag_ns == 10);
}

TEST_CASE("burst: events that arrive during work are applied first, then one prediction on the newest book",
          "[queue]") {
  // events at 0, 5, 8; features take 10 ns each, predictions 100 ns
  const std::vector<std::int64_t> a = {0, 5, 8, 500};
  const std::vector<float> f = {10, 10, 10, 10}, p = {100, 100, 100, 100};
  const auto q = hp::simulate_queue(a, f, p);
  // 0: update done at 10; events 1 and 2 already waiting, skip prediction
  // 1: update 10 -> 20, event 2 waiting; 2: update 20 -> 30, nothing waiting: predict 30 -> 130
  // 3: arrives 500, update 510, predict -> 610
  REQUIRE(q.src == std::vector<std::uint32_t>{2, 3});
  CHECK(q.done == std::vector<std::int64_t>{130, 610});
  CHECK(q.max_lag_ns == 22);   // event 2 arrived at 8, its update finished at 30
}

TEST_CASE("a slow prediction makes the next events wait", "[queue]") {
  const std::vector<std::int64_t> a = {0, 50, 60};
  const std::vector<float> f = {10, 10, 10}, p = {100, 100, 100};
  const auto q = hp::simulate_queue(a, f, p);
  // 0: update 0 -> 10, nothing waiting (next at 50): predict 10 -> 110
  // 1 and 2 waited: update 110 -> 120 (event 2 waiting), 120 -> 130, predict -> 230
  REQUIRE(q.src == std::vector<std::uint32_t>{0, 2});
  CHECK(q.done == std::vector<std::int64_t>{110, 230});
  CHECK(q.max_lag_ns == 70);   // event 1: arrived 50, done 120
}

TEST_CASE("a faster model skips fewer predictions in the same burst", "[queue]") {
  std::vector<std::int64_t> a;
  for (int i = 0; i < 100; ++i) a.push_back(i * 20);       // an event every 20 ns
  const std::vector<float> f(100, 5.0f), fast(100, 10.0f), slow(100, 1000.0f);
  const auto qf = hp::simulate_queue(a, f, fast), qs = hp::simulate_queue(a, f, slow);
  CHECK(qf.src.size() == 100);
  CHECK(qs.src.size() < 10);
  CHECK(qs.src.back() == 99);
}
