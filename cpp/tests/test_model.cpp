// The C++ evaluators reproduce the Python/LightGBM raw scores, and both tree layouts agree.
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include "hp/features.hpp"
#include "hp/formats.hpp"
#include "hp/model.hpp"
#include "support.hpp"

namespace {

constexpr double kTol = 1e-9;

template <class M>
double worst_diff(const M& model, const hp::Reference& ref, std::uint32_t col) {
  double worst = 0;
  for (std::uint64_t r = 0; r < ref.n; ++r) {
    if (!ref.has_mid[r]) continue;
    const hp::FeatureRow x(&ref.X[r * ref.n_features], hp::kNumFeatures);
    worst = std::max(worst, std::abs(model.raw(x) - ref.raw[r * ref.n_models + col]));
  }
  return worst;
}

}  // namespace

TEST_CASE("raw scores match the reference on the reference features", "[model]") {
  REQUIRE_BRIDGE_DATA();
  const auto& order = test::manifest()["model_order"];   // logistic, W1, W2, W3
  const auto ref = hp::load_reference(test::data("reference_drop.bin"));
  for (std::uint32_t col = 0; col < order.size(); ++col) {
    const std::string name = order[col];
    const auto f = hp::load_model(test::data("models/" + name + ".bin"));
    if (f.kind == 0) {
      const double w = worst_diff(hp::LinearModel(f), ref, col);
      INFO(name << " worst |C++ - Python| = " << w);
      CHECK(w <= kTol);   // numpy's matrix product may sum in a different order, so not bit-exact
    } else {
      const double wp = worst_diff(hp::PointerTrees(f), ref, col);
      const double wf = worst_diff(hp::FlatTrees(f), ref, col);
      INFO(name << " worst diff: pointer " << wp << ", flat " << wf);
      CHECK(wp <= kTol);
      CHECK(wf <= kTol);
    }
  }
}

TEST_CASE("the shift fires on exactly as many sample rows as in Python", "[model]") {
  REQUIRE_BRIDGE_DATA();
  const auto& m = test::manifest();
  const auto smp = hp::load_sample(test::data("sample.bin"));
  for (const std::string name : {"W1", "W2", "W3"}) {
    const hp::FlatTrees model(hp::load_model(test::data("models/" + name + ".bin")));
    std::size_t fired = 0;
    for (std::uint64_t r = 0; r < smp.n; ++r)
      fired += hp::shift_of(model.raw(hp::FeatureRow(&smp.X[r * smp.n_features], hp::kNumFeatures)), model.cutoff_raw()) != 0;
    INFO(name);
    CHECK(fired == m["sample"]["fire_counts"][name].get<std::size_t>());
  }
}

TEST_CASE("model on C++-computed features matches Python end to end (10:30 slice)", "[model]") {
  REQUIRE_BRIDGE_DATA();
  // Features and model together: a 1-ULP feature difference could in principle send a row down a
  // different branch. Count rows whose raw score differs from Python's.
  const auto ev = hp::load_events(test::data("events.bin"), "HPEV");
  const auto ref = hp::load_reference(test::data("reference_drop.bin"));
  const hp::FlatTrees w1(hp::load_model(test::data("models/W1.bin")));
  auto fs = std::make_unique<hp::FeatureState>();
  std::size_t differ = 0;
  for (std::uint64_t r = 0; r < ref.n; ++r) {
    if (!fs->update(ev.rec[ref.first_seq + r])) continue;
    differ += std::abs(w1.raw(fs->x()) - ref.raw[r * ref.n_models + 1]) > kTol;
  }
  CHECK(differ == 0);
}

TEST_CASE("pointer-tree memory layout (adjacency ratio, for the S3 discussion)", "[model][info]") {
  REQUIRE_BRIDGE_DATA();
  for (const std::string name : {"W1", "W2", "W3"}) {
    const hp::PointerTrees t(hp::load_model(test::data("models/" + name + ".bin")));
    WARN(name << ": " << t.n_trees() << " trees, share of children right after their parent = " << t.adjacency_ratio());
  }
}
