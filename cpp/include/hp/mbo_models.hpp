// Models for the MBO forecaster that model.hpp doesn't have (plan v10, Section 3.3).
//
//   OneFeature  the weighted-mid baseline: forecast = beta * x[k]
//   Mlp<T, W>   the MLP from python/mbo/train_mlp.py: 164 inputs (52 features + 16 x 7 history),
//               signed log, standardize, then 164 -> W -> W -> 1 with ReLU. T is the number type
//               (double, or float as a speed option, plan 5.3).
//
// Linear and tree models reuse LinearModelT / FlatTreesT / PointerTreesT from model.hpp with
// N = MboFeatures::kNumAll. All weights live in memory allocated at load time, 64-byte aligned.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <vector>

#include "hp/formats.hpp"
#include "hp/mbo_features.hpp"

namespace hp {

inline constexpr int kMboIn = MboFeatures::kNumAll;                                    // 52
inline constexpr int kMlpIn = MboFeatures::kNumAll + MboFeatures::kHist * MboFeatures::kHistW;   // 164

class OneFeature {
 public:
  OneFeature(int k, double beta) : k_(k), beta_(beta) {}
  double raw(std::span<const double, kMboIn> x) const noexcept { return beta_ * x[k_]; }

 private:
  int k_;
  double beta_;
};

// The hidden width stored in an "HPMP" file, so the caller can pick the matching Mlp<T, W>.
inline int mlp_width(const std::string& path) {
  MappedFile f(path);
  struct H { char magic[4]; std::uint32_t version, n_in, width; } h{};
  if (f.size() < sizeof(H)) throw FormatError(path + ": too short");
  std::memcpy(&h, f.data(), sizeof(H));
  check_magic(h.magic, "HPMP", h.version, path);
  return static_cast<int>(h.width);
}

// File "HPMP": header <4sIII> (magic, version, n_in, width), then float64 arrays:
// mu[n_in], sd[n_in], W1[width][n_in], b1[width], W2[width][width], b2[width], W3[width], b3.
template <class T, int W>
class Mlp {
 public:
  explicit Mlp(const std::string& path) {
    MappedFile f(path);
    struct H { char magic[4]; std::uint32_t version, n_in, width; } h{};
    if (f.size() < sizeof(H)) throw FormatError(path + ": too short");
    std::memcpy(&h, f.data(), sizeof(H));
    check_magic(h.magic, "HPMP", h.version, path);
    if (h.n_in != kMlpIn || h.width != W) throw FormatError(path + ": wrong MLP shape");
    const std::size_t n = 2 * kMlpIn + W * kMlpIn + W + W * W + W + W + 1;
    if (f.size() != sizeof(H) + 8 * n) throw FormatError(path + ": wrong size");
    const auto v = copy_out<double>(f, sizeof(H), n);
    std::size_t o = 0;
    for (int i = 0; i < kMlpIn; ++i) mu_[i] = static_cast<T>(v[o++]);
    for (int i = 0; i < kMlpIn; ++i) inv_sd_[i] = static_cast<T>(1.0 / v[o++]);
    for (int r = 0; r < W; ++r) for (int c = 0; c < kMlpIn; ++c) w1_[r][c] = static_cast<T>(v[o++]);
    for (int r = 0; r < W; ++r) b1_[r] = static_cast<T>(v[o++]);
    for (int r = 0; r < W; ++r) for (int c = 0; c < W; ++c) w2_[r][c] = static_cast<T>(v[o++]);
    for (int r = 0; r < W; ++r) b2_[r] = static_cast<T>(v[o++]);
    for (int c = 0; c < W; ++c) w3_[c] = static_cast<T>(v[o++]);
    b3_ = static_cast<T>(v[o++]);
  }

  // x: the 52 features, h: the 16 x 7 history. No allocation: scratch lives in the object, so one
  // Mlp must not be used from two threads at once.
  double raw(std::span<const double, kMboIn> x, std::span<const float, kMlpIn - kMboIn> h) const noexcept {
    for (int i = 0; i < kMboIn; ++i) z_[i] = (slog(static_cast<T>(x[i])) - mu_[i]) * inv_sd_[i];
    for (int i = 0; i < kMlpIn - kMboIn; ++i) z_[kMboIn + i] = (slog(static_cast<T>(h[i])) - mu_[kMboIn + i]) * inv_sd_[kMboIn + i];
    for (int r = 0; r < W; ++r) {
      T s = b1_[r];
      for (int c = 0; c < kMlpIn; ++c) s += w1_[r][c] * z_[c];
      a1_[r] = s > 0 ? s : 0;
    }
    T out = b3_;
    for (int r = 0; r < W; ++r) {
      T s = b2_[r];
      for (int c = 0; c < W; ++c) s += w2_[r][c] * a1_[c];
      out += w3_[r] * (s > 0 ? s : 0);
    }
    return static_cast<double>(out);
  }

 private:
  static T slog(T v) noexcept { return v < 0 ? -std::log1p(-v) : std::log1p(v); }

  alignas(64) T mu_[kMlpIn], inv_sd_[kMlpIn];
  alignas(64) T w1_[W][kMlpIn];
  alignas(64) T b1_[W];
  alignas(64) T w2_[W][W];
  alignas(64) T b2_[W], w3_[W];
  T b3_{};
  alignas(64) mutable T z_[kMlpIn];
  alignas(64) mutable T a1_[W];
};

}  // namespace hp
