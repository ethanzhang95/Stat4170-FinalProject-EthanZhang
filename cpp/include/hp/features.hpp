// The 18 features, updated one event at a time. A line-by-line port of stream_features in
// python/finance/dev/engine.py (design doc 1.5). Step numbers in the comments match the doc.
//
// Exactness: every feature except vol_30s is (integer) / (integer) with both values below 2^53.
// CPython computes that as double(a) / double(b), the same IEEE operation as here, so those 17
// features should match Python bit for bit as long as the compiler does not fuse multiply-adds
// (-ffp-contract=off, set on the hp_core target). vol_30s goes through pow(), whose last bit can
// differ between math libraries, so it is compared with a 1e-9 tolerance.
//
// The object holds about 0.6 MB of rings: create it on the heap (std::make_unique), not the stack.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>

#include "hp/constants.hpp"
#include "hp/formats.hpp"
#include "hp/ring.hpp"

namespace hp {

class FeatureState {
 public:
  // Index of each feature in x(), in the same order as FEATURES in engine.py.
  enum : int {
    kSpread, kImbalance, kRet100ms, kRet1s, kRet10s, kFlow1s, kFlow10s, kTrades1s, kVol30s,
    kOfi1q, kOfi10q, kOfi100q, kOfi100ms, kOfi1sTime, kOfi1sNorm, kWmidDev, kMsSinceMove, kTradeImb1s
  };

  FeatureState() noexcept { ofi_cum_.push(0); }   // Python: ofi_cum = [0]

  // Apply one tape event (quote or trade; never a prescribed fill). Returns true once a valid
  // quote has been seen, i.e. when x() holds this event's feature row.
  bool update(const EventRec& e) noexcept {
    const std::int64_t t = e.t_us;
    if (e.kind == kKindQuote) {
      // Step 1: only valid quotes (ask > bid) change any state. Locked and crossed quotes are ignored.
      const std::int64_t b = e.p1, a = e.p2;
      if (a > b) {
        const std::int64_t bs = e.s1, as = e.s2, nm = b + a;
        std::int64_t e_ofi = 0;
        if (!has_mid_) {
          v_t_ = t;
          mids_.push({t, nm});                   // the first valid quote counts as a mid change
        } else {
          // Order flow imbalance against the previous valid quote (Cont, Kukanov and Stoikov 2014)
          e_ofi = (b >= bid_ ? bs : 0) - (b <= bid_ ? bsz_ : 0) - (a <= ask_ ? as : 0) + (a >= ask_ ? asz_ : 0);
          if (nm != m2_) {
            const double d = static_cast<double>(nm - m2_) / static_cast<double>(2 * kTickPx);
            v_ = v_ * std::pow(vol_base(), static_cast<double>(-(t - v_t_)) / static_cast<double>(kVolHalfLifeUs)) + d * d;
            v_t_ = t;
            mids_.push({t, nm});
          }
        }
        ofi_cum_.push(ofi_cum_.back() + e_ofi);  // every valid quote, the first included
        if (ofi_cum_.size() > kOfiCumKeep) ofi_cum_.evict_to(ofi_cum_.tail() - kOfiCumKeep);
        ofi_.push({t, e_ofi});
        ofi_sum_[0] += e_ofi;
        ofi_sum_[1] += e_ofi;
        m2_ = nm;
        bid_ = b;
        ask_ = a;
        bsz_ = bs;
        asz_ = as;
        has_mid_ = true;
      }
    } else {
      // Step 2: a trade. Its sign compares 2 x price with the mid *before* this event (0 at the mid
      // and before any valid quote). Trades before the first quote still count.
      std::int32_t sign = 0;
      if (has_mid_) {
        const std::int64_t s = 2 * e.p1 - m2_;
        sign = s > 0 ? 1 : (s < 0 ? -1 : 0);
      }
      const std::int64_t signed_size = sign * e.s1;
      trades_.push({t, signed_size, sign});
      flow_sum_[0] += signed_size;
      flow_sum_[1] += signed_size;
      ++count_;
      csign_ += sign;
    }

    // Step 3: evict everything that has left its window (t - W, t], on every event.
    for (int k = 0; k < 2; ++k) {
      while (flow_cur_[k] < trades_.tail() && trades_.at(flow_cur_[k]).t <= t - kFlowWindowsUs[k]) {
        flow_sum_[k] -= trades_.at(flow_cur_[k]).signed_size;
        ++flow_cur_[k];
      }
    }
    while (cnt_cur_ < trades_.tail() && trades_.at(cnt_cur_).t <= t - kCountWindowUs) {
      --count_;
      csign_ -= trades_.at(cnt_cur_).sign;
      ++cnt_cur_;
    }
    for (int k = 0; k < 2; ++k) {
      while (ofi_cur_[k] < ofi_.tail() && ofi_.at(ofi_cur_[k]).t <= t - kOfiWindowsUs[k]) {
        ofi_sum_[k] -= ofi_.at(ofi_cur_[k]).e;
        ++ofi_cur_[k];
      }
    }
    trades_.evict_to(std::min({flow_cur_[0], flow_cur_[1], cnt_cur_}));
    ofi_.evict_to(std::min(ofi_cur_[0], ofi_cur_[1]));

    // Step 4: no feature row until a valid quote exists.
    if (!has_mid_) return false;

    // Step 5: the feature row, in Python's order and evaluation order.
    const double spread = static_cast<double>(ask_ - bid_) / static_cast<double>(kTickPx);
    const std::int64_t depth = bsz_ + asz_;
    const double imb = depth > 0 ? static_cast<double>(bsz_ - asz_) / static_cast<double>(depth) : 0.0;
    x_[kSpread] = spread;
    x_[kImbalance] = imb;
    for (int k = 0; k < 3; ++k) {
      const std::int64_t edge = t - kRetWindowsUs[k];
      // cursor = last mid change at or before t - W (an anchor that stays in the ring)
      while (ret_cur_[k] + 1 < mids_.tail() && mids_.at(ret_cur_[k] + 1).t <= edge) ++ret_cur_[k];
      const MidChg& m = mids_.at(ret_cur_[k]);
      x_[kRet100ms + k] = m.t <= edge ? static_cast<double>(m2_ - m.m2) / static_cast<double>(2 * kTickPx) : 0.0;
    }
    mids_.evict_to(std::min({ret_cur_[0], ret_cur_[1], ret_cur_[2]}));
    x_[kFlow1s] = static_cast<double>(flow_sum_[0]);
    x_[kFlow10s] = static_cast<double>(flow_sum_[1]);
    x_[kTrades1s] = static_cast<double>(count_);
    x_[kVol30s] = std::sqrt(v_ * std::pow(vol_base(), static_cast<double>(-(t - v_t_)) / static_cast<double>(kVolHalfLifeUs)));
    for (int k = 0; k < 3; ++k) {
      const std::int64_t back = static_cast<std::int64_t>(ofi_cum_.tail()) - 1 - kOfiQuoteWindows[k];
      const std::uint64_t j = static_cast<std::uint64_t>(std::max<std::int64_t>(back, 0));
      x_[kOfi1q + k] = static_cast<double>(ofi_cum_.back() - ofi_cum_.at(j));
    }
    x_[kOfi100ms] = static_cast<double>(ofi_sum_[0]);
    x_[kOfi1sTime] = static_cast<double>(ofi_sum_[1]);
    x_[kOfi1sNorm] = depth > 0 ? static_cast<double>(ofi_sum_[kOfi1sIndex]) / static_cast<double>(depth) : 0.0;
    x_[kWmidDev] = spread / 2 * imb;
    x_[kMsSinceMove] = static_cast<double>(t - mids_.back().t) / 1000.0;
    x_[kTradeImb1s] = count_ ? static_cast<double>(csign_) / static_cast<double>(count_) : 0.0;
    return true;
  }

  std::span<const double, kNumFeatures> x() const noexcept { return x_; }
  bool has_mid() const noexcept { return has_mid_; }
  std::int64_t m2() const noexcept { return m2_; }

  // Ring capacities, checked against the observed maxima in manifest.json["ring_max"].
  static constexpr std::size_t kMidCap = 8192, kTradeCap = 16384, kOfiCap = 4096, kOfiCumCap = 128;
  static constexpr std::uint64_t kOfiCumKeep = 101;   // ofi_100q needs the last 101 cumulative values

 private:
  struct MidChg { std::int64_t t, m2; };
  struct Trade { std::int64_t t, signed_size; std::int32_t sign; };
  struct OfiEv { std::int64_t t, e; };

  // The base of the volatility decay, read through a volatile so the compiler must call pow(2, x)
  // exactly like CPython's `2.0 ** x`. Clang is allowed to rewrite pow(2.0, x) as exp2(x), whose
  // last bit can differ.
  static double vol_base() noexcept {
    static volatile double base = 2.0;
    return base;
  }

  // last valid quote
  std::int64_t bid_ = 0, ask_ = 0, bsz_ = 0, asz_ = 0, m2_ = 0;
  bool has_mid_ = false;
  // mid changes and the three return-window anchors
  Ring<MidChg, kMidCap> mids_;
  std::uint64_t ret_cur_[3] = {0, 0, 0};
  // trades: flow over 1 s and 10 s, count and sign over 1 s
  Ring<Trade, kTradeCap> trades_;
  std::uint64_t flow_cur_[2] = {0, 0}, cnt_cur_ = 0;
  std::int64_t flow_sum_[2] = {0, 0}, count_ = 0, csign_ = 0;
  // order flow imbalance over the last 0.1 s and 1 s, and over the last 1, 10, 100 valid quotes
  Ring<OfiEv, kOfiCap> ofi_;
  std::uint64_t ofi_cur_[2] = {0, 0};
  std::int64_t ofi_sum_[2] = {0, 0};
  Ring<std::int64_t, kOfiCumCap> ofi_cum_;
  // volatility: decayed sum of squared mid changes and the time it was last updated
  double v_ = 0.0;
  std::int64_t v_t_ = 0;
  std::array<double, kNumFeatures> x_{};
};

}  // namespace hp
