// Features from Databento MBO (plan v10, Section 3.2), computed one exchange event at a time.
//
// An exchange event ("group") is every record up to and including the one with the F_LAST flag
// (plan 2.2). apply() takes one record and returns true at the end of a group. Only then may row()
// be called, so a forecast never sees part of an event.
//
// Features:
//   0-17   the 18 CS3 features (FeatureState, unchanged). The book feeds it a quote whenever the
//          top of book changes at the end of a group, and a trade for every T record. Prices are
//          converted to its units (1e-6 dollars) and times to microseconds after New York midnight.
//          Groups that change neither leave these 18 as of the last update.
//   18-51  book and queue features (names in kBookNames).
// History (MLP only): the last kHist add, cancel, modify and trade records, kHistW numbers each.
//
// No allocation after construction. Create it on the heap (the book and rings are large).
#pragma once
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <span>

#include "hp/features.hpp"
#include "hp/mbo.hpp"
#include "hp/ring.hpp"

namespace hp {

class MboFeatures {
 public:
  static constexpr int kNumBook = 34;
  static constexpr int kNumAll = kNumFeatures + kNumBook;
  static constexpr int kHist = 16, kHistW = 7;
  static constexpr std::int64_t kTouchWindowsNs[2] = {100'000, 1'000'000};   // 100 us, 1 ms

  enum : int {
    kImbL3 = kNumFeatures, kImbL5, kBidDepth5, kAskDepth5, kBidGapTicks, kAskGapTicks,
    kBidCount0, kAskCount0, kBidFront, kAskFront, kBidSize0, kAskSize0,
    kBidSize1, kBidSize2, kBidSize3, kBidSize4, kAskSize1, kAskSize2, kAskSize3, kAskSize4,
    kTouch0,                       // 12 values: window (100us, 1ms) x side (bid, ask) x (add, cancel, trade)
    kUsSincePrevGroup = kTouch0 + 12, kUsSinceMidChange
  };
  static_assert(kUsSinceMidChange == kNumAll - 1);

  static constexpr const char* kBookNames[kNumBook] = {
      "imb_l3", "imb_l5", "bid_depth5", "ask_depth5", "bid_gap_ticks", "ask_gap_ticks",
      "bid_count0", "ask_count0", "bid_front", "ask_front", "bid_size0", "ask_size0",
      "bid_size1", "bid_size2", "bid_size3", "bid_size4", "ask_size1", "ask_size2", "ask_size3", "ask_size4",
      "add_bid_100us", "cxl_bid_100us", "trd_bid_100us", "add_ask_100us", "cxl_ask_100us", "trd_ask_100us",
      "add_bid_1ms", "cxl_bid_1ms", "trd_bid_1ms", "add_ask_1ms", "cxl_ask_1ms", "trd_ask_1ms",
      "us_since_prev_group", "us_since_mid_change"};
  static constexpr const char* kHistNames[kHistW] = {"side", "is_add", "is_cancel", "is_trade",
                                                      "ticks_from_mid", "log1p_size", "log1p_age_us"};

  MboFeatures(std::int64_t centre_px, std::int64_t ny_midnight_ns)
      : book_(centre_px), fs_(std::make_unique<FeatureState>()), midnight_ns_(ny_midnight_ns) {}

  // Feed one record. Returns true when it ends an exchange event (its F_LAST flag is set).
  bool apply(const MboRec& r) noexcept {
    note_activity(r);
    if (r.action == 'T' && r.price != kUndefPrice) {
      EventRec e{};
      e.t_us = to_us(r.ts_event);
      e.p1 = r.price / 1000;
      e.s1 = r.size;
      e.kind = kKindTrade;
      fs_->update(e);
    }
    if (!book_.apply(r)) [[unlikely]] fatal("order pool full");
    if (!(r.flags & kFLast)) return false;
    end_group(r.ts_event);
    return true;
  }

  // The feature row after the last completed group. Returns false without a two-sided book.
  // with_hist = false skips the 16 x 7 event history, which only the MLP reads.
  bool row(bool with_hist = true) noexcept {
    const std::int64_t b = book_.best_bid_px(), a = book_.best_ask_px();
    if (b == kUndefPrice || a == kUndefPrice || a <= b || !fs_->has_mid()) return false;
    const auto cs3 = fs_->x();
    for (int i = 0; i < kNumFeatures; ++i) x_[i] = cs3[i];

    std::int64_t bsz[5] = {}, asz[5] = {}, bpx[5] = {}, apx[5] = {};
    std::int32_t bct0 = 0, act0 = 0;
    int nb = 0, na = 0;
    book_.bids(5, [&](int d, std::int64_t p, const Book::Level& L) { bsz[d] = L.size; bpx[d] = p; if (d == 0) bct0 = L.count; nb = d + 1; });
    book_.asks(5, [&](int d, std::int64_t p, const Book::Level& L) { asz[d] = L.size; apx[d] = p; if (d == 0) act0 = L.count; na = d + 1; });
    auto imb = [&](int n) {
      std::int64_t sb = 0, sa = 0;
      for (int i = 0; i < n; ++i) { sb += bsz[i]; sa += asz[i]; }
      return sb + sa > 0 ? static_cast<double>(sb - sa) / static_cast<double>(sb + sa) : 0.0;
    };
    x_[kImbL3] = imb(3);
    x_[kImbL5] = imb(5);
    x_[kBidDepth5] = static_cast<double>(bsz[0] + bsz[1] + bsz[2] + bsz[3] + bsz[4]);
    x_[kAskDepth5] = static_cast<double>(asz[0] + asz[1] + asz[2] + asz[3] + asz[4]);
    x_[kBidGapTicks] = nb > 1 ? static_cast<double>((bpx[0] - bpx[1]) / kPxTick) : 0.0;
    x_[kAskGapTicks] = na > 1 ? static_cast<double>((apx[1] - apx[0]) / kPxTick) : 0.0;
    x_[kBidCount0] = bct0;
    x_[kAskCount0] = act0;
    x_[kBidFront] = book_.front_bid_size();
    x_[kAskFront] = book_.front_ask_size();
    x_[kBidSize0] = static_cast<double>(bsz[0]);
    x_[kAskSize0] = static_cast<double>(asz[0]);
    for (int i = 0; i < 4; ++i) {
      x_[kBidSize1 + i] = static_cast<double>(bsz[i + 1]);
      x_[kAskSize1 + i] = static_cast<double>(asz[i + 1]);
    }
    for (int w = 0; w < 2; ++w)
      for (int s = 0; s < 2; ++s)
        for (int k = 0; k < 3; ++k) x_[kTouch0 + w * 6 + s * 3 + k] = static_cast<double>(touch_sum_[w][s][k]);
    x_[kUsSincePrevGroup] = static_cast<double>(t_ns_ - prev_t_ns_) / 1000.0;
    x_[kUsSinceMidChange] = static_cast<double>(t_ns_ - mid_change_ns_) / 1000.0;

    if (!with_hist) return true;

    // event history, newest first
    const std::int64_t mid2 = b + a;
    for (int k = 0; k < kHist; ++k) {
      float* h = &hist_[k * kHistW];
      if (static_cast<std::uint64_t>(k) >= hist_ring_.size()) {
        for (int j = 0; j < kHistW; ++j) h[j] = 0.0f;
        continue;
      }
      const Hist& e = hist_ring_.at(hist_ring_.tail() - 1 - k);
      h[0] = static_cast<float>(e.side);
      h[1] = e.kind == 0;
      h[2] = e.kind == 1;
      h[3] = e.kind == 2;
      h[4] = static_cast<float>(static_cast<double>(2 * e.price - mid2) / static_cast<double>(2 * kPxTick));
      h[5] = static_cast<float>(std::log1p(static_cast<double>(e.size)));
      h[6] = static_cast<float>(std::log1p(static_cast<double>(t_ns_ - e.t) / 1000.0));
    }
    return true;
  }

  std::span<const double, kNumAll> x() const noexcept { return x_; }
  std::span<const float, kHist * kHistW> hist() const noexcept { return hist_; }
  std::int64_t t_ns() const noexcept { return t_ns_; }                       // time of the last group
  std::int64_t t_us() const noexcept { return to_us(t_ns_); }                // after New York midnight
  // bid + ask in 1e-9 dollars after the last group (0 without a valid two-sided book)
  std::int64_t mid2() const noexcept { return mid2_; }
  const Book& book() const noexcept { return book_; }

 private:
  struct Touch { std::int64_t t; std::uint8_t side, kind; std::uint32_t size; };   // side 0 bid, 1 ask
  struct Hist { std::int64_t t, price; std::uint32_t size; std::int8_t side; std::uint8_t kind; };

  std::int64_t to_us(std::int64_t ns) const noexcept { return (ns - midnight_ns_) / 1000; }

  // Record activity at the touch and in the history, before the record changes the book.
  void note_activity(const MboRec& r) noexcept {
    std::uint8_t kind;
    std::int8_t sign;
    std::uint8_t book_side;                // which side of the book the record acts on
    if (r.action == 'A' || r.action == 'M') kind = 0;
    else if (r.action == 'C') kind = 1;
    else if (r.action == 'T') kind = 2;
    else return;
    if (r.side == 'B') { sign = 1; book_side = kind == 2 ? 1 : 0; }        // a buy aggressor takes the ask
    else if (r.side == 'A') { sign = -1; book_side = kind == 2 ? 0 : 1; }
    else return;
    // A record without a price would overflow ticks_from_mid. None occur in the 15 days (checked Dec 8).
    if (r.price == kUndefPrice) [[unlikely]] return;
    const std::int64_t t = static_cast<std::int64_t>(r.ts_event);
    hist_ring_.push({t, r.price, r.size, sign, kind});
    if (hist_ring_.size() > kHist) hist_ring_.evict_to(hist_ring_.tail() - kHist);

    const std::int64_t best = book_side == 0 ? book_.best_bid_px() : book_.best_ask_px();
    bool at_touch;
    if (kind == 0) at_touch = best == kUndefPrice || (book_side == 0 ? r.price >= best : r.price <= best);
    else if (kind == 1) at_touch = r.price == best;
    else at_touch = true;                  // a trade always takes the touch
    if (!at_touch) return;
    touch_.push({t, book_side, kind, r.size});
    for (int w = 0; w < 2; ++w) touch_sum_[w][book_side][kind] += r.size;
  }

  void end_group(std::uint64_t ts) noexcept {
    prev_t_ns_ = t_ns_;
    t_ns_ = static_cast<std::int64_t>(ts);
    // drop touch activity that has left each window (t - W, t]
    for (int w = 0; w < 2; ++w)
      while (touch_cur_[w] < touch_.tail() && touch_.at(touch_cur_[w]).t <= t_ns_ - kTouchWindowsNs[w]) {
        const Touch& e = touch_.at(touch_cur_[w]);
        touch_sum_[w][e.side][e.kind] -= e.size;
        ++touch_cur_[w];
      }
    touch_.evict_to(std::min(touch_cur_[0], touch_cur_[1]));

    // feed the CS3 features a quote when the top of book changed
    const std::int64_t b = book_.best_bid_px(), a = book_.best_ask_px();
    std::int64_t bs = 0, as = 0;
    book_.bids(1, [&](int, std::int64_t, const Book::Level& L) { bs = L.size; });
    book_.asks(1, [&](int, std::int64_t, const Book::Level& L) { as = L.size; });
    if (b != top_[0] || a != top_[1] || bs != top_[2] || as != top_[3]) {
      top_[0] = b; top_[1] = a; top_[2] = bs; top_[3] = as;
      if (b != kUndefPrice && a != kUndefPrice) {
        EventRec e{};
        e.t_us = to_us(t_ns_);
        e.p1 = b / 1000;
        e.p2 = a / 1000;
        e.s1 = bs;
        e.s2 = as;
        e.kind = kKindQuote;
        fs_->update(e);
      }
    }
    const std::int64_t m = (b != kUndefPrice && a != kUndefPrice && a > b) ? b + a : 0;
    if (m != 0 && m != last_valid_mid2_) {
      mid_change_ns_ = t_ns_;
      last_valid_mid2_ = m;
    }
    mid2_ = m;
  }

  Book book_;
  std::unique_ptr<FeatureState> fs_;
  std::int64_t midnight_ns_;
  std::int64_t t_ns_ = 0, prev_t_ns_ = 0, mid_change_ns_ = 0, mid2_ = 0, last_valid_mid2_ = 0;
  std::int64_t top_[4] = {kUndefPrice, kUndefPrice, -1, -1};
  Ring<Touch, 1u << 16> touch_;
  std::uint64_t touch_cur_[2] = {0, 0};
  std::int64_t touch_sum_[2][2][3] = {};
  Ring<Hist, 32> hist_ring_;
  std::array<double, kNumAll> x_{};
  std::array<float, kHist * kHistW> hist_{};
};

}  // namespace hp
