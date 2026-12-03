// The CS3 inventory-skew quoting rule plus the model's one-tick shift. A port of quote_tick in
// python/finance/dev/engine.py (design doc 1.7), in integer $1e-6 units.
//
// quote_tick keeps two different "last quotes": best_bid/best_ask come from EVERY quote (locked and
// crossed ones included), while mid only comes from valid quotes. So this class keeps its own last
// quote, separate from FeatureState's last valid quote.
//
// No rounding is needed: every input is a whole number of cents (quote prices are checked at load),
// so Python's round(x, 2) never changes anything.
#pragma once
#include <algorithm>
#include <cstdint>

#include "hp/constants.hpp"
#include "hp/formats.hpp"

namespace hp {

class Strategy {
 public:
  // Any quote. Updates the best bid and ask; a valid one (ask > bid) also means a mid exists.
  void on_quote(std::int64_t t_us, std::int64_t bid, std::int64_t ask) noexcept {
    t_us_ = t_us;
    bid_ = bid;
    ask_ = ask;
    if (ask > bid) seen_valid_ = true;
  }
  // A trade only moves the clock (quote_tick sets book["time"] for trades too).
  void on_trade(std::int64_t t_us) noexcept { t_us_ = t_us; }
  // A prescribed fill: inventory changes and the filled side has no working order any more, so the
  // next decision re-sends it (quote_tick sets working[side] = None on OrderFilled).
  void on_fill(std::int64_t signed_size) noexcept {
    inv_ += static_cast<std::int32_t>(signed_size);
    if (signed_size > 0) work_bid_ = kOff;
    else if (signed_size < 0) work_ask_ = kOff;
  }

  // The decision after one message, given the shift the model holds (+1, 0, -1 ticks).
  Decision decide(std::int8_t shift, std::uint64_t pred_seq) noexcept {
    Decision d{};
    d.inv = inv_;
    d.shift = shift;
    d.pred_seq = pred_seq;
    if (seen_valid_) {                               // quote_tick returns early while there is no mid
      std::int64_t want_bid = kOff, want_ask = kOff;
      if (kOpenUs <= t_us_ && t_us_ < kCloseUs) {
        const std::int64_t skew = static_cast<std::int64_t>(inv_) * kSkewPxPerShare;
        const std::int64_t s = static_cast<std::int64_t>(shift) * kTickPx;
        want_bid = std::min(bid_ - kOffsetPx - skew + s, ask_ - kTickPx);   // clamp: never cross
        want_ask = std::max(ask_ + kOffsetPx - skew + s, bid_ + kTickPx);
        if (!(inv_ < kMaxInventory)) want_bid = kOff;
        if (!(inv_ > -kMaxInventory)) want_ask = kOff;
      }
      if (want_bid != work_bid_) {                   // re-send (or cancel) only on a change
        d.flags |= want_bid == kOff ? kBidCxl : kBidSent;
        work_bid_ = want_bid;
      }
      if (want_ask != work_ask_) {
        d.flags |= want_ask == kOff ? kAskCxl : kAskSent;
        work_ask_ = want_ask;
      }
    }
    if (work_bid_ != kOff) {
      d.flags |= kBidOn;
      d.bid_px = work_bid_;
    }
    if (work_ask_ != kOff) {
      d.flags |= kAskOn;
      d.ask_px = work_ask_;
    }
    return d;
  }

  std::int32_t inventory() const noexcept { return inv_; }

 private:
  static constexpr std::int64_t kOff = -1;           // no working order on that side (prices are positive)
  std::int64_t t_us_ = 0, bid_ = 0, ask_ = 0;
  bool seen_valid_ = false;
  std::int32_t inv_ = 0;
  std::int64_t work_bid_ = kOff, work_ask_ = kOff;
};

}  // namespace hp
