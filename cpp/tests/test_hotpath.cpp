// Decisions: the C++ inline hot path reproduces the real Python quote_tick (driven by the prescribed
// fill stream) exactly, for W0 and W1, on two fresh-state slices and the full day, with both tree
// layouts. Also: pointer and flat trees give identical decisions for every model (the S0 = S3 bar),
// and on_event never allocates.
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include "hp/formats.hpp"
#include "hp/hotpath.hpp"
#include "hp/model.hpp"
#include "support.hpp"

// ------------------------------------------------------------------ allocation counter for this test binary
namespace {
std::atomic<std::size_t> g_allocs{0};
}
void* operator new(std::size_t n) {
  g_allocs.fetch_add(1, std::memory_order_relaxed);
  if (void* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {

struct RunResult {
  std::size_t n = 0, mismatches = 0, allocs = 0;
  std::uint64_t hash = 0;
  std::string first;
};

std::string show(const hp::Decision& d) {
  return "bid " + std::to_string(d.bid_px) + " ask " + std::to_string(d.ask_px) + " inv " + std::to_string(d.inv) +
         " shift " + std::to_string(d.shift) + " flags " + std::to_string(d.flags) + " pred " +
         std::to_string(static_cast<long long>(d.pred_seq));
}

// Run messages [first, first + n) of stream.bin through a fresh hot path; compare with `want` if given.
template <class M>
RunResult run(const hp::Events& st, const M& model, std::uint64_t first, std::uint64_t n, const hp::DecisionFile* want) {
  hp::InlineHotPath<M> hot(model);
  hp::DecisionHash h;
  RunResult res;
  const std::size_t a0 = g_allocs.load();
  for (std::uint64_t i = 0; i < n; ++i) {
    const hp::Decision d = hot.on_event(st.rec[first + i]);
    h.add(d);
    if (want && !(d == want->dec[i])) {
      if (res.mismatches == 0)
        res.first = "message " + std::to_string(first + i) + " (seq " + std::to_string(st.rec[first + i].seq) +
                    "): C++ " + show(d) + " | Python " + show(want->dec[i]);
      ++res.mismatches;
    }
  }
  res.allocs = g_allocs.load() - a0;
  res.n = n;
  res.hash = h.value();
  return res;
}

void check_against_python(const std::string& range) {
  const auto st = hp::load_events(test::data("stream.bin"), "HPST");
  const hp::NoModel none;
  const auto w1f = hp::load_model(test::data("models/W1.bin"));
  const hp::PointerTrees w1p(w1f);
  const hp::FlatTrees w1(w1f);

  const auto d0 = hp::load_decisions(test::data("decisions_" + range + "_W0.bin"));
  const auto r0 = run(st, none, d0.first, d0.dec.size(), &d0);
  INFO("W0 " << range << ": " << r0.n << " messages, first mismatch: " << r0.first);
  CHECK(r0.mismatches == 0);

  const auto d1 = hp::load_decisions(test::data("decisions_" + range + "_W1.bin"));
  const auto rp = run(st, w1p, d1.first, d1.dec.size(), &d1);
  const auto rf = run(st, w1, d1.first, d1.dec.size(), &d1);
  INFO("W1 " << range << " pointer first mismatch: " << rp.first);
  INFO("W1 " << range << " flat first mismatch: " << rf.first);
  CHECK(rp.mismatches == 0);
  CHECK(rf.mismatches == 0);
  CHECK(rp.hash == rf.hash);
}

}  // namespace

TEST_CASE("decisions match Python quote_tick on the opening slice", "[hotpath]") {
  REQUIRE_BRIDGE_DATA();
  check_against_python("open");
}

TEST_CASE("decisions match Python quote_tick on the 10:30 slice", "[hotpath]") {
  REQUIRE_BRIDGE_DATA();
  check_against_python("drop");
}

TEST_CASE("decisions match Python quote_tick on the full day", "[hotpath][slow]") {
  REQUIRE_BRIDGE_DATA();
  check_against_python("full");
}

TEST_CASE("pointer and flat trees make identical decisions for every model (S0 = S3)", "[hotpath]") {
  REQUIRE_BRIDGE_DATA();
  const auto st = hp::load_events(test::data("stream.bin"), "HPST");
  const auto& dec = test::manifest()["decisions"]["drop_W0"];
  const auto first = dec["first_stream_index"].get<std::uint64_t>(), n = dec["n"].get<std::uint64_t>();
  for (const std::string name : {"W2", "W3"}) {
    const auto f = hp::load_model(test::data("models/" + name + ".bin"));
    const hp::PointerTrees p(f);
    const hp::FlatTrees fl(f);
    const auto rp = run(st, p, first, n, nullptr), rf = run(st, fl, first, n, nullptr);
    INFO(name);
    CHECK(rp.hash == rf.hash);
  }
}

TEST_CASE("on_event never allocates", "[hotpath]") {
  REQUIRE_BRIDGE_DATA();
  const auto st = hp::load_events(test::data("stream.bin"), "HPST");
  const hp::FlatTrees w1(hp::load_model(test::data("models/W1.bin")));
  const hp::LinearModel lin(hp::load_model(test::data("models/logistic.bin")));
  // counted only inside the message loop (the FeatureState is allocated once, in the constructor)
  CHECK(run(st, w1, 0, 200'000, nullptr).allocs == 0);
  CHECK(run(st, lin, 0, 200'000, nullptr).allocs == 0);
  CHECK(run(st, hp::NoModel{}, 0, 200'000, nullptr).allocs == 0);
}
