// The bridge files load, match the manifest, and obey the rules the hot path relies on.
#include <cstdint>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "hp/constants.hpp"
#include "hp/features.hpp"
#include "hp/formats.hpp"
#include "support.hpp"

TEST_CASE("C++ constants match the Python settings in the manifest", "[formats]") {
  REQUIRE_BRIDGE_DATA();
  const auto& m = test::manifest();
  const auto& fs = m["feature_settings"];
  for (int k = 0; k < 3; ++k) REQUIRE(fs["ret_windows_us"][k].get<std::int64_t>() == hp::kRetWindowsUs[k]);
  for (int k = 0; k < 2; ++k) REQUIRE(fs["flow_windows_us"][k].get<std::int64_t>() == hp::kFlowWindowsUs[k]);
  REQUIRE(fs["count_window_us"].get<std::int64_t>() == hp::kCountWindowUs);
  REQUIRE(fs["vol_half_life_us"].get<std::int64_t>() == hp::kVolHalfLifeUs);
  for (int k = 0; k < 3; ++k) REQUIRE(fs["ofi_quote_windows"][k].get<int>() == hp::kOfiQuoteWindows[k]);
  for (int k = 0; k < 2; ++k) REQUIRE(fs["ofi_windows_us"][k].get<std::int64_t>() == hp::kOfiWindowsUs[k]);
  REQUIRE(fs["ofi_windows_us"][hp::kOfi1sIndex].get<std::int64_t>() == 1'000'000);
  REQUIRE(fs["trade_sign_tie"].get<int>() == 0);
  REQUIRE(m["features"].size() == static_cast<std::size_t>(hp::kNumFeatures));

  const auto& s = m["strategy"];
  REQUIRE(s["tick_px"].get<std::int64_t>() == hp::kTickPx);
  REQUIRE(s["offset_px"].get<std::int64_t>() == hp::kOffsetPx);
  REQUIRE(s["skew_px_per_share"].get<std::int64_t>() == hp::kSkewPxPerShare);
  REQUIRE(s["max_inventory"].get<std::int32_t>() == hp::kMaxInventory);
  REQUIRE(s["order_size"].get<std::int32_t>() == hp::kOrderSize);
  REQUIRE(s["open_us"].get<std::int64_t>() == hp::kOpenUs);
  REQUIRE(s["close_us"].get<std::int64_t>() == hp::kCloseUs);
}

TEST_CASE("ring capacities leave at least 2x headroom over the busiest window of the day", "[formats]") {
  REQUIRE_BRIDGE_DATA();
  const auto& r = test::manifest()["ring_max"];
  CHECK(hp::FeatureState::kMidCap >= 2 * (r["mid_changes_10s"].get<std::size_t>() + 1));
  CHECK(hp::FeatureState::kTradeCap >= 2 * r["trades_10s"].get<std::size_t>());
  CHECK(hp::FeatureState::kOfiCap >= 2 * r["valid_quotes_1s"].get<std::size_t>());
}

TEST_CASE("events.bin and stream.bin load and agree", "[formats]") {
  REQUIRE_BRIDGE_DATA();
  const auto ev = hp::load_events(test::data("events.bin"), "HPEV");
  const auto st = hp::load_events(test::data("stream.bin"), "HPST");
  const auto& m = test::manifest();
  REQUIRE(st.rec.size() == m["stream"]["n"].get<std::size_t>());
  REQUIRE(st.rec.size() == ev.rec.size() + m["stream"]["n_fills"].get<std::size_t>());
  REQUIRE(ev.tape_hash == st.tape_hash);

  std::size_t j = 0, fills = 0, subcent = 0, bad_order = 0;
  for (std::size_t i = 0; i < st.rec.size(); ++i) {
    const auto& r = st.rec[i];
    if (r.kind == hp::kKindFill) {
      ++fills;
      // a fill comes right after its trade (or after another fill of the same trade)
      const auto& prev = st.rec[i - 1];
      if (i == 0 || prev.seq != r.seq || prev.t_us != r.t_us || prev.kind == hp::kKindQuote) ++bad_order;
      continue;
    }
    const auto& e = ev.rec[j];
    if (e.seq != j || r.seq != e.seq || r.t_us != e.t_us || r.p1 != e.p1 || r.p2 != e.p2 || r.kind != e.kind) ++bad_order;
    if (j > 0 && e.t_us < ev.rec[j - 1].t_us) ++bad_order;
    if (e.kind == hp::kKindQuote && (e.p1 % hp::kTickPx != 0 || e.p2 % hp::kTickPx != 0)) ++subcent;
    ++j;
  }
  REQUIRE(j == ev.rec.size());
  REQUIRE(fills == m["stream"]["n_fills"].get<std::size_t>());
  REQUIRE(bad_order == 0);
  REQUIRE(subcent == 0);   // why the strategy never needs to round (design doc 1.3)
}

TEST_CASE("model files load and are in preorder", "[formats]") {
  REQUIRE_BRIDGE_DATA();
  const auto& m = test::manifest();
  for (const char* name : {"W1", "W2", "W3"}) {
    const auto f = hp::load_model(test::data(std::string("models/") + name + ".bin"));
    REQUIRE(f.kind == 1);
    REQUIRE(f.nodes.size() == m["models"][name]["nodes"].get<std::size_t>());
    REQUIRE(f.offsets.size() == m["models"][name]["trees"].get<std::size_t>() + 1);
    REQUIRE(f.cutoff_raw == m["models"][name]["cutoff_raw"].get<double>());
    std::size_t not_preorder = 0;
    for (std::size_t i = 0; i < f.nodes.size(); ++i)
      if (f.nodes[i].feature >= 0 && f.nodes[i].left != static_cast<std::int32_t>(i + 1)) ++not_preorder;
    REQUIRE(not_preorder == 0);
  }
  const auto lin = hp::load_model(test::data("models/logistic.bin"));
  REQUIRE(lin.kind == 0);
  REQUIRE(lin.w.size() == static_cast<std::size_t>(hp::kNumFeatures));
}

TEST_CASE("decision record layout matches the Python dtype", "[formats]") {
  REQUIRE_BRIDGE_DATA();
  const auto d = hp::load_decisions(test::data("decisions_open_W0.bin"));
  REQUIRE(d.dec.size() == test::manifest()["decisions"]["open_W0"]["n"].get<std::size_t>());
  REQUIRE(d.model_id == 0);
  std::size_t noncanonical = 0;
  for (const auto& x : d.dec) {
    if (!(x.flags & hp::kBidOn) && x.bid_px != 0) ++noncanonical;
    if (!(x.flags & hp::kAskOn) && x.ask_px != 0) ++noncanonical;
    if (x.pad[0] || x.pad[1]) ++noncanonical;
  }
  REQUIRE(noncanonical == 0);
}
