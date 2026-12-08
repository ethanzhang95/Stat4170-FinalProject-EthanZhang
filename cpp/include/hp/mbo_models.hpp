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
// All parameters of an "HPMP" file of width W, in file order.
inline std::vector<double> load_mlp_params(const std::string& path, int W) {
  MappedFile f(path);
  struct H { char magic[4]; std::uint32_t version, n_in, width; } h{};
  if (f.size() < sizeof(H)) throw FormatError(path + ": too short");
  std::memcpy(&h, f.data(), sizeof(H));
  check_magic(h.magic, "HPMP", h.version, path);
  if (h.n_in != kMlpIn || h.width != static_cast<std::uint32_t>(W)) throw FormatError(path + ": wrong MLP shape");
  const std::size_t n = 2 * kMlpIn + W * kMlpIn + W + W * W + W + W + 1;
  if (f.size() != sizeof(H) + 8 * n) throw FormatError(path + ": wrong size");
  return copy_out<double>(f, sizeof(H), n);
}

template <class T, int W>
class Mlp {
 public:
  explicit Mlp(const std::string& path) {
    const auto v = load_mlp_params(path, W);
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

// Fast MLP (Dec 8 optimization), float only. Same answer as Mlp<float, W>, bit for bit:
//   * The weights are stored transposed and each layer loops "for input c: for output r", so every
//     output still adds its terms in the same order, but the inner loop runs across the W outputs
//     with unit stride and the compiler vectorizes it (no reordering of any sum).
//   * Signed log from a table for half-integers in [-kK, kK] (flags, ticks from mid, counts, small
//     sizes), filled with the same slog expression, and log1p for everything else.
template <int W>
class MlpFast {
 public:
  static constexpr int kK = 512;

  explicit MlpFast(const std::string& path) {
    const auto v = load_mlp_params(path, W);
    std::size_t o = 0;
    for (int i = 0; i < kMlpIn; ++i) mu_[i] = static_cast<float>(v[o++]);
    for (int i = 0; i < kMlpIn; ++i) inv_sd_[i] = static_cast<float>(1.0 / v[o++]);
    for (int r = 0; r < W; ++r) for (int c = 0; c < kMlpIn; ++c) w1t_[c][r] = static_cast<float>(v[o++]);
    for (int r = 0; r < W; ++r) b1_[r] = static_cast<float>(v[o++]);
    for (int r = 0; r < W; ++r) for (int c = 0; c < W; ++c) w2t_[c][r] = static_cast<float>(v[o++]);
    for (int r = 0; r < W; ++r) b2_[r] = static_cast<float>(v[o++]);
    for (int c = 0; c < W; ++c) w3_[c] = static_cast<float>(v[o++]);
    b3_ = static_cast<float>(v[o++]);
    for (int k = -2 * kK; k <= 2 * kK; ++k) lut_[k + 2 * kK] = slog(static_cast<float>(k) * 0.5f);
  }

  double raw(std::span<const double, kMboIn> x, std::span<const float, kMlpIn - kMboIn> h) const noexcept {
    for (int i = 0; i < kMboIn; ++i) z_[i] = (slog_fast(static_cast<float>(x[i])) - mu_[i]) * inv_sd_[i];
    for (int i = 0; i < kMlpIn - kMboIn; ++i) z_[kMboIn + i] = (slog_fast(h[i]) - mu_[kMboIn + i]) * inv_sd_[kMboIn + i];
    alignas(64) float a[W], s[W];
    for (int r = 0; r < W; ++r) a[r] = b1_[r];
    for (int c = 0; c < kMlpIn; ++c) {
      const float zc = z_[c];
      for (int r = 0; r < W; ++r) a[r] += w1t_[c][r] * zc;
    }
    for (int r = 0; r < W; ++r) a[r] = a[r] > 0 ? a[r] : 0;
    for (int r = 0; r < W; ++r) s[r] = b2_[r];
    for (int c = 0; c < W; ++c) {
      const float ac = a[c];
      for (int r = 0; r < W; ++r) s[r] += w2t_[c][r] * ac;
    }
    float out = b3_;
    for (int r = 0; r < W; ++r) out += w3_[r] * (s[r] > 0 ? s[r] : 0);
    return static_cast<double>(out);
  }

  static float slog(float v) noexcept { return v < 0 ? -std::log1p(-v) : std::log1p(v); }

  float slog_fast(float v) const noexcept {
    const float v2 = v + v;                                   // exact
    if (std::abs(v2) <= static_cast<float>(2 * kK)) {
      const int k = static_cast<int>(v2);
      if (static_cast<float>(k) == v2) return k == 0 ? v : lut_[k + 2 * kK];   // slog(+-0) = +-0
    }
    return slog(v);
  }

 private:
  alignas(64) float mu_[kMlpIn], inv_sd_[kMlpIn];
  alignas(64) float w1t_[kMlpIn][W];
  alignas(64) float b1_[W];
  alignas(64) float w2t_[W][W];
  alignas(64) float b2_[W], w3_[W];
  float b3_{};
  alignas(64) float lut_[4 * kK + 1];
  alignas(64) mutable float z_[kMlpIn];
};

}  // namespace hp
