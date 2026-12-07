// Check the C++ book against Databento's MBP-10: top 10 levels per side (price, size, order count)
// at every MBP-10 record, exactly as python/mbo/check_book.py does for the Python book.
// Also reports the time to apply one MBO record.
//
//   hp_book_check data/mbo_bin/mbo/xnas-itch-spy-mbo-20260812.bin data/mbo_bin/mbp10/xnas-itch-spy-mbp10-20260812.bin
#include <chrono>
#include <cstdio>
#include <memory>
#include <tuple>

#include "hp/mbo.hpp"

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: %s <mbo.bin> <mbp10.bin>\n", argv[0]);
    return 2;
  }
  const auto mbo = hp::load_recs<hp::MboRec>(argv[1], "MBO1");
  const auto mbp = hp::load_recs<hp::Mbp10Rec>(argv[2], "MP10");
  auto book = std::make_unique<hp::Book>(hp::centre_price(mbo.rec));

  // Pass 1: compare with MBP-10.
  std::size_t j = 0, checked = 0, bad = 0, first_bad = SIZE_MAX;
  auto pos = [](const auto& r) { return std::tuple(r.ts_event, r.sequence); };
  for (const auto& r : mbo.rec) {
    if (!book->apply(r)) {
      std::fprintf(stderr, "order pool full\n");
      return 1;
    }
    if (!(r.flags & hp::kFLast)) continue;
    while (j < mbp.rec.size() && pos(mbp.rec[j]) <= pos(r)) {
      if (j + 1 < mbp.rec.size() && pos(mbp.rec[j + 1]) <= pos(r)) { ++j; continue; }
      const hp::Mbp10Rec& m = mbp.rec[j];
      bool ok = true;
      hp::Mbp10Level got[10];
      for (auto& g : got) g = {hp::kUndefPrice, hp::kUndefPrice, 0, 0, 0, 0};
      book->bids(10, [&](int d, std::int64_t px, const hp::Book::Level& L) {
        got[d].bid_px = px; got[d].bid_sz = static_cast<std::uint32_t>(L.size); got[d].bid_ct = static_cast<std::uint32_t>(L.count);
      });
      book->asks(10, [&](int d, std::int64_t px, const hp::Book::Level& L) {
        got[d].ask_px = px; got[d].ask_sz = static_cast<std::uint32_t>(L.size); got[d].ask_ct = static_cast<std::uint32_t>(L.count);
      });
      for (int d = 0; d < 10; ++d) {
        const auto& w = m.lv[d];
        const auto& g = got[d];
        ok = ok && g.bid_px == w.bid_px && g.ask_px == w.ask_px && g.bid_sz == w.bid_sz && g.ask_sz == w.ask_sz &&
             g.bid_ct == w.bid_ct && g.ask_ct == w.ask_ct;
      }
      ++checked;
      if (!ok && bad++ == 0) first_bad = j;
      ++j;
    }
  }
  std::printf("mbo records %zu, mbp records %zu\n", mbo.rec.size(), mbp.rec.size());
  std::printf("checked %zu, mismatched %zu (first at mbp index %zd)\n", checked, bad,
              bad ? static_cast<std::ptrdiff_t>(first_bad) : -1);
  std::printf("live orders at end %zu, cancels for unknown orders %llu\n", book->live_orders(),
              static_cast<unsigned long long>(book->unknown_cancels()));

  // Pass 2: time the book alone (5 repetitions, best and median of total time).
  double best = 1e300, times[5];
  std::int64_t sink = 0;
  for (int rep = 0; rep < 5; ++rep) {
    book->clear();
    const auto t0 = std::chrono::steady_clock::now();
    for (const auto& r : mbo.rec) {
      book->apply(r);
      sink += book->best_bid_px() & 1;
    }
    const auto t1 = std::chrono::steady_clock::now();
    times[rep] = std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(mbo.rec.size());
    best = std::min(best, times[rep]);
  }
  std::sort(times, times + 5);
  std::printf("apply + best bid per record: best %.1f ns, median %.1f ns (sink %lld)\n", best, times[2],
              static_cast<long long>(sink));
  return bad == 0 ? 0 : 1;
}
