// Platform assumptions the rest of the code relies on.
// If one of these fails on a new machine, stop and look before trusting any measurement.
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdint>

#include <catch2/catch_test_macros.hpp>

TEST_CASE("platform is 64-bit and little-endian", "[platform]") {
    STATIC_REQUIRE(sizeof(void*) == 8);
    STATIC_REQUIRE(std::endian::native == std::endian::little);  // binary messages are written little-endian
}

TEST_CASE("8-byte atomics are lock-free", "[platform]") {
    // The S5 seqlock stores every payload field as a relaxed 8-byte atomic (Boehm's recipe).
    STATIC_REQUIRE(std::atomic<std::uint64_t>::is_always_lock_free);
    STATIC_REQUIRE(std::atomic<std::int64_t>::is_always_lock_free);
    STATIC_REQUIRE(std::atomic<double>::is_always_lock_free);
}

TEST_CASE("steady_clock is monotonic", "[platform]") {
    STATIC_REQUIRE(std::chrono::steady_clock::is_steady);
    const auto a = std::chrono::steady_clock::now();
    const auto b = std::chrono::steady_clock::now();
    REQUIRE(b >= a);
}
