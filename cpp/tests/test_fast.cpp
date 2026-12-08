// The fast variants (Dec 8 optimization) give the same answer as the plain ones, bit for bit.
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "hp/formats.hpp"
#include "hp/mbo_features.hpp"
#include "hp/mbo_models.hpp"
#include "hp/model.hpp"
#include "support.hpp"

namespace {

std::string mbo_model(const std::string& name) { return test::data_dir() + "/../models/valid/cpp/" + name; }

// Rows that sit exactly on, one float above and one float below the split thresholds of each feature,
// mixed with random values, all float-rounded like the replay's inputs.
template <int N>
std::vector<double> probe_rows(const hp::ModelFile& f, std::size_t n_rows, std::uint32_t seed) {
  std::vector<std::vector<float>> thr(N);
  for (const auto& r : f.nodes)
    if (r.feature >= 0) thr[r.feature].push_back(static_cast<float>(r.value));
  std::mt19937 rng(seed);
  std::vector<double> X(n_rows * N);
  for (std::size_t i = 0; i < n_rows; ++i)
    for (int j = 0; j < N; ++j) {
      float v;
      if (thr[j].empty() || rng() % 8 == 0) {
        v = std::uniform_real_distribution<float>(-1e4f, 1e4f)(rng);
      } else {
        v = thr[j][rng() % thr[j].size()];
        const unsigned c = rng() % 3;
        if (c == 1) v = std::nextafter(v, std::numeric_limits<float>::infinity());
        if (c == 2) v = std::nextafter(v, -std::numeric_limits<float>::infinity());
      }
      X[i * N + j] = static_cast<double>(v);
    }
  return X;
}

template <int N, int G>
std::size_t count_mismatches(const hp::ModelFile& f, const std::vector<double>& X) {
  const hp::FlatTreesT<N> flat(f);
  const hp::FastTreesT<N, G> fast(f);
  std::size_t bad = 0;
  for (std::size_t i = 0; i * N < X.size(); ++i) {
    const hp::FeatureRowN<N> x(&X[i * N], N);
    bad += flat.raw(x) != fast.raw(x);   // exact equality on purpose
  }
  return bad;
}

template <int N>
void check_all_groups(const hp::ModelFile& f, const std::vector<double>& X, const std::string& name) {
  INFO(name);
  CHECK(count_mismatches<N, 1>(f, X) == 0);
  CHECK(count_mismatches<N, 4>(f, X) == 0);
  CHECK(count_mismatches<N, 8>(f, X) == 0);
  CHECK(count_mismatches<N, 16>(f, X) == 0);
  CHECK(count_mismatches<N, 32>(f, X) == 0);
}

}  // namespace

TEST_CASE("fdown gives the largest float not above t", "[fast]") {
  using FT = hp::FastTreesT<4, 1>;
  std::mt19937_64 rng(4170);
  for (int i = 0; i < 200000; ++i) {
    const double t = std::ldexp(std::uniform_real_distribution<double>(-1.0, 1.0)(rng), static_cast<int>(rng() % 80) - 40);
    const float v = FT::fdown(t);
    REQUIRE(static_cast<double>(v) <= t);
    REQUIRE(static_cast<double>(std::nextafter(v, std::numeric_limits<float>::infinity())) > t);
  }
  CHECK(FT::fdown(1.0) == 1.0f);
  CHECK(FT::fdown(0.1) < 0.1f);   // 0.1f rounds up, so fdown steps one float down
}

TEST_CASE("fast trees equal flat trees bit for bit on the CS3 models", "[fast]") {
  REQUIRE_BRIDGE_DATA();
  const auto ref = hp::load_reference(test::data("reference_drop.bin"));
  for (const std::string name : {"W1", "W2", "W3"}) {
    const auto f = hp::load_model(test::data("models/" + name + ".bin"));
    std::vector<double> X(ref.X.begin(), ref.X.begin() + static_cast<std::ptrdiff_t>(ref.n * ref.n_features));
    for (double& v : X) v = static_cast<double>(static_cast<float>(v));
    check_all_groups<hp::kNumFeatures>(f, X, name + " reference rows");
    check_all_groups<hp::kNumFeatures>(f, probe_rows<hp::kNumFeatures>(f, 20000, 1), name + " threshold probes");
  }
}

TEST_CASE("fast trees equal flat trees bit for bit on the MBO models", "[fast]") {
  constexpr int N = hp::MboFeatures::kNumAll;
  for (const std::string name : {"trees_small_100us.bin", "trees_big_100us.bin", "trees_big_1ms.bin", "trees_big_50ms.bin"}) {
    if (!std::filesystem::exists(mbo_model(name))) SKIP("no MBO models: run python/mbo/export_models.py valid");
    const auto f = hp::load_model(mbo_model(name), N);
    check_all_groups<N>(f, probe_rows<N>(f, 5000, 2), name + " threshold probes");
  }
}

TEST_CASE("fast MLP equals the float MLP bit for bit", "[fast]") {
  constexpr int NX = hp::kMboIn, NH = hp::kMlpIn - hp::kMboIn;
  for (const std::string name : {"mlp_1ms.bin", "mlp_50ms.bin"}) {
    if (!std::filesystem::exists(mbo_model(name))) SKIP("no MBO models: run python/mbo/export_models.py valid");
    const int width = hp::mlp_width(mbo_model(name));
    auto check = [&]<int W>() {
      const auto slow = std::make_unique<hp::Mlp<float, W>>(mbo_model(name));
      const auto fast = std::make_unique<hp::MlpFast<W>>(mbo_model(name));
      for (int k = -4 * hp::MlpFast<W>::kK; k <= 4 * hp::MlpFast<W>::kK; ++k) {   // table and fallback around it
        const float v = static_cast<float>(k) * 0.25f;
        REQUIRE(std::bit_cast<std::uint32_t>(fast->slog_fast(v)) == std::bit_cast<std::uint32_t>(hp::MlpFast<W>::slog(v)));
      }
      std::mt19937 rng(4170);
      std::vector<double> x(NX);
      std::vector<float> hh(NH);
      auto draw = [&]() -> float {
        switch (rng() % 5) {
          case 0: return static_cast<float>(static_cast<int>(rng() % 41) - 20);            // small integers
          case 1: return static_cast<float>(static_cast<int>(rng() % 4001) - 2000) * 0.5f;   // half-integers, some past the table
          case 2: return static_cast<float>(rng() % 3) - 1.0f;                               // flags
          case 3: return std::uniform_real_distribution<float>(-5.0f, 5.0f)(rng);
          default: return std::uniform_real_distribution<float>(-1e5f, 1e5f)(rng);
        }
      };
      std::size_t bad = 0;
      for (int row = 0; row < 20000; ++row) {
        for (auto& v : x) v = static_cast<double>(draw());
        for (auto& v : hh) v = draw();
        const std::span<const double, NX> xs(x.data(), NX);
        const std::span<const float, NH> hs(hh.data(), NH);
        bad += slow->raw(xs, hs) != fast->raw(xs, hs);
      }
      INFO(name);
      CHECK(bad == 0);
    };
    if (width == 32) check.template operator()<32>();
    else check.template operator()<64>();
  }
}
