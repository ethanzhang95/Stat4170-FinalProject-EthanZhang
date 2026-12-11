// Platform assumptions the rest of the code relies on.
// If one of these fails on a new machine, stop and look before trusting any measurement.
#include <bit>
#include <chrono>

#include <catch2/catch_test_macros.hpp>

TEST_CASE("platform is 64-bit and little-endian", "[platform]") {
    STATIC_REQUIRE(sizeof(void*) == 8);
    STATIC_REQUIRE(std::endian::native == std::endian::little);  // binary messages are written little-endian
}

TEST_CASE("steady_clock is monotonic", "[platform]") {
    STATIC_REQUIRE(std::chrono::steady_clock::is_steady);
    const auto a = std::chrono::steady_clock::now();
    const auto b = std::chrono::steady_clock::now();
    REQUIRE(b >= a);
}
