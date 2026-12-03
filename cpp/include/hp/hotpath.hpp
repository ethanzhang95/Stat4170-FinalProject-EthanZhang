// The inline hot path (S0 to S3) and the types Section 2 will share between threads (design doc 1.8).
//
// One call to on_event per stream message:
//   tape event        -> update features (skipped for W0) -> model raw score -> shift -> strategy decision
//   prescribed fill   -> strategy.on_fill -> decision with the shift already held
// The template parameter picks the model at compile time, so there are no virtual calls in the loop.
#pragma once
#include <array>
#include <cstdint>
#include <memory>
#include <type_traits>

#include "hp/constants.hpp"
#include "hp/features.hpp"
#include "hp/formats.hpp"
#include "hp/model.hpp"
#include "hp/strategy.hpp"

namespace hp {

// Shared between the hot path and the model thread in S4/S5 (Section 2). Section 2 copies these as
// arrays of 8-byte words through relaxed atomics, so they must be trivially copyable with every
// field 8 bytes wide and no padding holes.
struct Snapshot {
  std::uint64_t seq;                       // tape seq of the event the features describe
  std::int64_t t_us;                       // its market time
  std::array<double, kNumFeatures> x;
};
struct Prediction {
  std::uint64_t seq;                       // seq of the snapshot the prediction was made from
  std::int64_t t_us;
  double raw;
  std::uint64_t pad;
};
static_assert(std::is_trivially_copyable_v<Snapshot> && sizeof(Snapshot) == 160);
static_assert(std::is_trivially_copyable_v<Prediction> && sizeof(Prediction) == 32);

template <class M>
class InlineHotPath {
 public:
  static constexpr bool kHasModel = !std::is_same_v<M, NoModel>;

  explicit InlineHotPath(const M& model) : model_(&model), features_(std::make_unique<FeatureState>()) {}

  Decision on_event(const EventRec& e) noexcept {
    if (e.kind == kKindFill) {
      strategy_.on_fill(e.s1);
    } else {
      if constexpr (kHasModel) {
        if (features_->update(e)) {
          shift_ = shift_of(model_->raw(features_->x()), model_->cutoff_raw());
          pred_seq_ = e.seq;
        } else {
          shift_ = 0;
          pred_seq_ = kNoPred;
        }
      }
      if (e.kind == kKindQuote) strategy_.on_quote(e.t_us, e.p1, e.p2);
      else strategy_.on_trade(e.t_us);
    }
    return strategy_.decide(shift_, pred_seq_);
  }

  const FeatureState& features() const { return *features_; }

 private:
  const M* model_;
  std::unique_ptr<FeatureState> features_;   // about 0.6 MB, so on the heap
  Strategy strategy_;
  std::int8_t shift_ = 0;
  std::uint64_t pred_seq_ = kNoPred;
};

// 64-bit FNV-1a over the bytes of every decision: a cheap fingerprint to compare two configurations.
// Decisions are canonical (zeroed padding, price 0 when off), so equal decisions give equal hashes.
class DecisionHash {
 public:
  void add(const Decision& d) noexcept {
    const auto* p = reinterpret_cast<const unsigned char*>(&d);
    for (std::size_t i = 0; i < sizeof(Decision); ++i) h_ = (h_ ^ p[i]) * 0x100000001b3ull;
  }
  std::uint64_t value() const noexcept { return h_; }

 private:
  std::uint64_t h_ = 0xcbf29ce484222325ull;
};

}  // namespace hp
