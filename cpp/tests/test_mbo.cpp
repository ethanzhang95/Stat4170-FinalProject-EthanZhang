// Book rules that MBP-10 can't check: place in line inside a level, modifies, clears, and orders
// outside the price window. Prices are in ticks of $0.01 around a $600 centre.
#include <catch2/catch_test_macros.hpp>
#include <memory>

#include "hp/mbo.hpp"

namespace {
constexpr std::int64_t kCentre = 600 * 100 * hp::kPxTick;   // $600.00
constexpr std::int64_t px(int ticks) { return kCentre + ticks * hp::kPxTick; }

hp::MboRec rec(char action, char side, std::uint64_t id, std::int64_t price, std::uint32_t size) {
  hp::MboRec r{};
  r.action = action;
  r.side = side;
  r.order_id = id;
  r.price = price;
  r.size = size;
  r.flags = hp::kFLast;
  return r;
}

struct Fixture {
  std::unique_ptr<hp::Book> b = std::make_unique<hp::Book>(kCentre, 1024);
  void on(char a, char s, std::uint64_t id, int ticks, std::uint32_t size) { REQUIRE(b->apply(rec(a, s, id, px(ticks), size))); }
};
}  // namespace

TEST_CASE("adds build levels and track the best prices", "[mbo]") {
  Fixture f;
  CHECK(f.b->best_bid_px() == hp::kUndefPrice);
  f.on('A', 'B', 1, -1, 100);
  f.on('A', 'B', 2, -2, 200);
  f.on('A', 'A', 3, 1, 300);
  f.on('A', 'B', 4, -1, 50);
  CHECK(f.b->best_bid_px() == px(-1));
  CHECK(f.b->best_ask_px() == px(1));
  int n = 0;
  f.b->bids(10, [&](int d, std::int64_t p, const hp::Book::Level& L) {
    if (d == 0) { CHECK(p == px(-1)); CHECK(L.size == 150); CHECK(L.count == 2); }
    if (d == 1) { CHECK(p == px(-2)); CHECK(L.size == 200); CHECK(L.count == 1); }
    ++n;
  });
  CHECK(n == 2);
}

TEST_CASE("the front of the line is the oldest order", "[mbo]") {
  Fixture f;
  f.on('A', 'B', 1, 0, 100);
  f.on('A', 'B', 2, 0, 200);
  CHECK(f.b->front_bid_size() == 100);
  f.on('C', 'B', 1, 0, 40);            // partial cancel keeps its place
  CHECK(f.b->front_bid_size() == 60);
  f.on('C', 'B', 1, 0, 60);            // full cancel: order 2 is now first
  CHECK(f.b->front_bid_size() == 200);
}

TEST_CASE("modifies: a size cut keeps its place, a size increase or new price goes to the back", "[mbo]") {
  Fixture f;
  f.on('A', 'A', 1, 2, 100);
  f.on('A', 'A', 2, 2, 200);
  f.on('M', 'A', 1, 2, 80);            // cut: still first
  CHECK(f.b->front_ask_size() == 80);
  f.on('M', 'A', 1, 2, 500);           // increase: now behind order 2
  CHECK(f.b->front_ask_size() == 200);
  f.on('M', 'A', 2, 1, 200);           // new, better price: a new best level
  CHECK(f.b->best_ask_px() == px(1));
  f.b->asks(1, [&](int, std::int64_t, const hp::Book::Level& L) { CHECK(L.count == 1); });
}

TEST_CASE("emptying the best level moves the best price", "[mbo]") {
  Fixture f;
  f.on('A', 'B', 1, -1, 100);
  f.on('A', 'B', 2, -5, 100);
  f.on('C', 'B', 1, -1, 100);
  CHECK(f.b->best_bid_px() == px(-5));
  f.on('C', 'B', 2, -5, 100);
  CHECK(f.b->best_bid_px() == hp::kUndefPrice);
}

TEST_CASE("clear empties the book, trades and fills leave it alone", "[mbo]") {
  Fixture f;
  f.on('A', 'B', 1, -1, 100);
  f.on('T', 'A', 0, -1, 30);
  f.on('F', 'B', 1, -1, 30);
  CHECK(f.b->front_bid_size() == 100);
  f.on('R', 'N', 0, 0, 0);
  CHECK(f.b->best_bid_px() == hp::kUndefPrice);
  CHECK(f.b->live_orders() == 0);
}

TEST_CASE("orders far outside the window are tracked but never shown", "[mbo]") {
  Fixture f;
  f.on('A', 'A', 1, hp::Book::kWindow, 100);      // far above the window
  CHECK(f.b->best_ask_px() == hp::kUndefPrice);
  CHECK(f.b->live_orders() == 1);
  f.on('C', 'A', 1, hp::Book::kWindow, 100);
  CHECK(f.b->live_orders() == 0);
  CHECK(f.b->unknown_cancels() == 0);
}

TEST_CASE("many orders with colliding hash slots survive deletes", "[mbo]") {
  Fixture f;
  for (std::uint64_t id = 1; id <= 900; ++id) f.on('A', 'B', id, -static_cast<int>(id % 7) - 1, 1);
  for (std::uint64_t id = 1; id <= 900; id += 2) f.on('C', 'B', id, -static_cast<int>(id % 7) - 1, 1);
  CHECK(f.b->live_orders() == 450);
  for (std::uint64_t id = 2; id <= 900; id += 2) f.on('C', 'B', id, -static_cast<int>(id % 7) - 1, 1);
  CHECK(f.b->live_orders() == 0);
  CHECK(f.b->unknown_cancels() == 0);
  CHECK(f.b->best_bid_px() == hp::kUndefPrice);
}

// Plan v10, Section 4.7 check 2: a sweep printed as several records is one exchange event. A forecast
// can only be made after a whole event, so it never sees part of the sweep.
#include "hp/mbo_features.hpp"

TEST_CASE("a multi-record sweep is applied all at once", "[mbo][leak]") {
  auto f = std::make_unique<hp::MboFeatures>(kCentre, 0);
  auto r = [](char a, char s, std::uint64_t id, int ticks, std::uint32_t size, std::uint64_t t, bool last) {
    hp::MboRec x = rec(a, s, id, px(ticks), size);
    x.ts_event = t;
    x.flags = last ? hp::kFLast : 0;
    return x;
  };
  // event 1: a two-sided book, two records
  CHECK_FALSE(f->apply(r('A', 'B', 1, -1, 100, 1000, false)));
  CHECK(f->apply(r('A', 'A', 2, 1, 100, 1000, true)));
  REQUIRE(f->row());
  CHECK(f->x()[hp::MboFeatures::kBidSize0] == 100);
  const std::int64_t mid_before = f->mid2();
  // event 2: a sell order sweeps the bid: trade, fill, then the cancel that empties the level
  CHECK_FALSE(f->apply(r('T', 'A', 0, -1, 100, 2000, false)));
  CHECK(f->mid2() == mid_before);            // nothing visible yet
  CHECK(f->t_ns() == 1000);
  CHECK_FALSE(f->apply(r('F', 'B', 1, -1, 100, 2000, false)));
  CHECK(f->mid2() == mid_before);
  CHECK(f->apply(r('C', 'B', 1, -1, 100, 2000, true)));
  CHECK(f->t_ns() == 2000);
  CHECK(f->mid2() == 0);                     // the bid side is gone: no two-sided book, no forecast
  CHECK_FALSE(f->row());
}
