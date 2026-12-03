#include <cstdint>

#include <catch2/catch_test_macros.hpp>

#include "hp/ring.hpp"

TEST_CASE("ring keeps absolute indices across wraparound", "[ring]") {
  hp::Ring<int, 8> r;
  for (int i = 0; i < 6; ++i) r.push(i);
  r.evict_to(4);                                   // live: 4, 5
  for (int i = 6; i < 12; ++i) r.push(i);          // wraps past the end of the buffer
  REQUIRE(r.head() == 4);
  REQUIRE(r.tail() == 12);
  REQUIRE(r.size() == 8);
  for (std::uint64_t i = r.head(); i < r.tail(); ++i) REQUIRE(r.at(i) == static_cast<int>(i));
  REQUIRE(r.back() == 11);
}

TEST_CASE("several cursors and evict_to the smallest", "[ring]") {
  hp::Ring<std::int64_t, 16> r;
  std::uint64_t fast = 0, slow = 0;               // like a 1 s and a 10 s window over the same items
  for (std::int64_t t = 0; t < 40; ++t) {
    r.push(t);
    while (fast < r.tail() && r.at(fast) <= t - 2) ++fast;
    while (slow < r.tail() && r.at(slow) <= t - 10) ++slow;
    r.evict_to(std::min(fast, slow));
    REQUIRE(r.size() <= 10);
    REQUIRE(r.at(slow) == std::max<std::int64_t>(t - 9, 0));
    REQUIRE(r.at(fast) == std::max<std::int64_t>(t - 1, 0));
  }
}

TEST_CASE("evict_to never moves backwards", "[ring]") {
  hp::Ring<int, 4> r;
  r.push(1);
  r.push(2);
  r.evict_to(1);
  r.evict_to(0);
  REQUIRE(r.head() == 1);
}
