// Canary for -ffp-contract=off. If the compiler fused a*b + c into one FMA instruction, features
// and model sums could differ from Python in the last bit. This picks numbers where the fused and
// unfused results differ, and checks we get the unfused one.
#include <cmath>

#include <catch2/catch_test_macros.hpp>

namespace {
// Inputs go through volatile so the compiler cannot work the answer out at compile time.
double mul_add(double a, double b, double c) { return a * b + c; }
}  // namespace

TEST_CASE("multiply-add is not fused (-ffp-contract=off)", "[fp]") {
  volatile double va = 1.0 + std::ldexp(1.0, -30), vb = 1.0 + std::ldexp(1.0, -30), vc = -(1.0 + std::ldexp(1.0, -29));
  const double a = va, b = vb, c = vc;
  // a*b = 1 + 2^-29 + 2^-60 exactly. Rounded to double that is 1 + 2^-29, so a*b + c = 0 when the
  // product is rounded first, but 2^-60 when fused.
  REQUIRE(std::fma(a, b, c) == std::ldexp(1.0, -60));
  REQUIRE(mul_add(a, b, c) == 0.0);
}
