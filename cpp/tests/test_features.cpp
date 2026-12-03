// The C++ feature state reproduces Python's stream_features: 17 features bit for bit, vol_30s within
// 1e-9 (it goes through pow, whose last bit can differ between math libraries).
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "hp/features.hpp"
#include "hp/formats.hpp"
#include "support.hpp"

namespace {

constexpr double kVolTol = 1e-9;

struct Mismatches {
  std::size_t rows = 0, per_feature[hp::kNumFeatures] = {}, has_mid = 0, m2 = 0;
  double worst_vol = 0;
  std::string first;
  std::size_t total() const {
    std::size_t s = has_mid + m2;
    for (auto c : per_feature) s += c;
    return s;
  }
};

void compare_row(Mismatches& mm, std::uint64_t seq, const double* got, const double* want) {
  ++mm.rows;
  for (int k = 0; k < hp::kNumFeatures; ++k) {
    const bool ok = k == hp::FeatureState::kVol30s ? std::abs(got[k] - want[k]) <= kVolTol : got[k] == want[k];
    if (k == hp::FeatureState::kVol30s) mm.worst_vol = std::max(mm.worst_vol, std::abs(got[k] - want[k]));
    if (!ok) {
      if (mm.total() == 0) {
        char buf[256];
        std::snprintf(buf, sizeof buf, "seq %llu feature %d: C++ %.17g (0x%016llx) vs Python %.17g (0x%016llx)",
                      static_cast<unsigned long long>(seq), k, got[k],
                      static_cast<unsigned long long>(std::bit_cast<std::uint64_t>(got[k])), want[k],
                      static_cast<unsigned long long>(std::bit_cast<std::uint64_t>(want[k])));
        mm.first = buf;
      }
      ++mm.per_feature[k];
    }
  }
}

void report(const Mismatches& mm) {
  std::string per;
  for (int k = 0; k < hp::kNumFeatures; ++k) per += std::to_string(mm.per_feature[k]) + " ";
  INFO("rows compared " << mm.rows << ", mismatches per feature: " << per << "| worst vol diff " << mm.worst_vol);
  INFO("first mismatch: " << mm.first);
  CHECK(mm.has_mid == 0);
  CHECK(mm.m2 == 0);
  CHECK(mm.total() == 0);
}

// Stream the slice's events from a fresh state and compare every row with the reference file.
void check_slice(const std::string& name) {
  const auto ev = hp::load_events(test::data("events.bin"), "HPEV");
  const auto ref = hp::load_reference(test::data("reference_" + name + ".bin"));
  auto fs = std::make_unique<hp::FeatureState>();
  Mismatches mm;
  for (std::uint64_t r = 0; r < ref.n; ++r) {
    const auto& e = ev.rec[ref.first_seq + r];
    const bool has = fs->update(e);
    if (has != static_cast<bool>(ref.has_mid[r])) ++mm.has_mid;
    if (!has) continue;
    if (fs->m2() != ref.m2[r]) ++mm.m2;
    compare_row(mm, e.seq, fs->x().data(), &ref.X[r * ref.n_features]);
  }
  report(mm);
}

}  // namespace

TEST_CASE("features match Python on the opening slice (fresh state, tape start)", "[features]") {
  REQUIRE_BRIDGE_DATA();
  check_slice("open");
}

TEST_CASE("features match Python on the 10:30 slice (busiest stretch, fresh state)", "[features]") {
  REQUIRE_BRIDGE_DATA();
  check_slice("drop");
}

TEST_CASE("features match Python on every 100th row of the full day", "[features]") {
  REQUIRE_BRIDGE_DATA();
  const auto ev = hp::load_events(test::data("events.bin"), "HPEV");
  const auto smp = hp::load_sample(test::data("sample.bin"));
  auto fs = std::make_unique<hp::FeatureState>();
  Mismatches mm;
  std::uint64_t next = 0;
  for (const auto& e : ev.rec) {
    const bool has = fs->update(e);
    if (next < smp.n && e.seq == smp.seq[next]) {
      REQUIRE(has);
      compare_row(mm, e.seq, fs->x().data(), &smp.X[next * smp.n_features]);
      ++next;
    }
  }
  REQUIRE(next == smp.n);
  report(mm);
}

namespace {
hp::EventRec quote(std::int64_t t, std::int64_t bid, std::int64_t ask, std::int64_t bs, std::int64_t as) {
  hp::EventRec e{};
  e.t_us = t, e.p1 = bid, e.p2 = ask, e.s1 = bs, e.s2 = as, e.kind = hp::kKindQuote;
  return e;
}
hp::EventRec trade(std::int64_t t, std::int64_t px, std::int64_t size) {
  hp::EventRec e{};
  e.t_us = t, e.p1 = px, e.s1 = size, e.kind = hp::kKindTrade;
  return e;
}
constexpr std::int64_t C = hp::kTickPx;   // one cent
}  // namespace

TEST_CASE("hand-built edge cases", "[features]") {
  auto fs = std::make_unique<hp::FeatureState>();
  using F = hp::FeatureState;
  // a trade before any quote: no row yet, but it is counted
  REQUIRE_FALSE(fs->update(trade(1'000'000, 100 * C, 5)));
  // a locked quote is ignored completely
  REQUIRE_FALSE(fs->update(quote(1'000'100, 100 * C, 100 * C, 10, 10)));
  // the first valid quote
  REQUIRE(fs->update(quote(1'000'200, 100 * C, 101 * C, 30, 10)));
  CHECK(fs->x()[F::kSpread] == 1.0);
  CHECK(fs->x()[F::kImbalance] == 0.5);
  CHECK(fs->x()[F::kTrades1s] == 1.0);             // the pre-quote trade is still inside 1 s
  CHECK(fs->x()[F::kFlow1s] == 0.0);               // ...but had sign 0
  CHECK(fs->x()[F::kOfi1q] == 0.0);                // first valid quote has OFI 0
  CHECK(fs->x()[F::kRet100ms] == 0.0);             // no mid change is 100 ms old yet
  CHECK(fs->x()[F::kMsSinceMove] == 0.0);
  // a trade exactly at the mid gets sign 0; one above gets +1
  fs->update(trade(1'000'300, 100 * C + C / 2, 7));
  CHECK(fs->x()[F::kFlow1s] == 0.0);
  fs->update(trade(1'000'400, 101 * C, 4));
  CHECK(fs->x()[F::kFlow1s] == 4.0);
  CHECK(fs->x()[F::kTradeImb1s] == 1.0 / 3.0);
  // window edge: an item exactly W old has left the window (t - W, t]
  fs->update(trade(2'000'000, 101 * C, 1));        // t - 1 s = 1'000'000: the first trade drops out
  CHECK(fs->x()[F::kTrades1s] == 3.0);
  // fewer than 100 quotes: ofi_100q sums everything so far
  fs->update(quote(2'000'100, 100 * C, 101 * C, 40, 10));   // bid size up 10 at the same bid: OFI +10
  CHECK(fs->x()[F::kOfi1q] == 10.0);
  CHECK(fs->x()[F::kOfi100q] == 10.0);
}
