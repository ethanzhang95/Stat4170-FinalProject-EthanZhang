// Replay one day through the forecaster for one model, as fast as possible (no sleeping), timing every
// step, then simulate waiting in bursts (plan v10, Sections 4.3 and 5.1).
//
//   hp_replay <mbo.bin> <models_dir> <model> <horizon> <out_dir>
//     model: wmid | linear | trees_small | trees_small_ptr | trees_small_fast | trees_big | trees_big_ptr |
//            trees_big_fast | mlp | mlp_f32 | mlp_fast
//     group: trees walked at once by the *_fast trees (4, 8, 16 or 32)
//     --cold: evict L1/L2 before every 1000th prediction and write only <model>_<h>.cold.json (worst case)
//
// One pass per model, so caches hold only what a single deployed model would use. For every exchange
// event in market hours it records:
//   f  ns to apply the event's records (book and incremental features)
//   p  ns to build the feature row and run the model (0 without a two-sided book)
//   pred the model's forecast of the mid move in ticks (the "as if instant" forecast)
// The model sees features rounded to float32, exactly as in training (rows_x.f32).
// Then the queue (hp/queue.hpp) gives the predictions that would actually have run and when they finished.
//
// Writes <out_dir>/<model>_<horizon>.{pred.f32, f.f32, p.f32, src.u32, done.i64, json}
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "hp/mbo_features.hpp"
#include "hp/mbo_models.hpp"
#include "hp/model.hpp"
#include "hp/queue.hpp"
#include "hp/timer.hpp"

namespace {
constexpr int kDefaultGroup = 16;   // trees walked at once by the fast trees; swept on AWS
using XRow = std::span<const double, hp::kMboIn>;
using HRow = std::span<const float, hp::kMlpIn - hp::kMboIn>;

template <class T>
void write_vec(const std::string& path, const std::vector<T>& v) {
  std::ofstream f(path, std::ios::binary);
  f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(T)));
  if (!f) throw std::runtime_error("cannot write " + path);
}

double pct(std::vector<float> v, double q) {
  if (v.empty()) return 0.0;
  const auto k = static_cast<std::size_t>(q * static_cast<double>(v.size() - 1));
  std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(k), v.end());
  return v[k];
}

template <class Predict>
int run(const hp::RecFile<hp::MboRec>& mbo, Predict&& predict, const std::string& stem, const std::string& label,
        bool needs_hist, bool cold) {
  constexpr std::int64_t kDayNs = 86'400'000'000'000, kEdtNs = 4 * 3'600'000'000'000;
  const std::int64_t mid_ts = static_cast<std::int64_t>(mbo.rec[mbo.rec.size() / 2].ts_event);
  const std::int64_t midnight = (mid_ts - kEdtNs) / kDayNs * kDayNs + kEdtNs;
  const std::int64_t open_ns = midnight + hp::kOpenUs * 1000, close_ns = midnight + hp::kCloseUs * 1000;
  const hp::TimerCal cal = hp::calibrate_timer();

  auto feat = std::make_unique<hp::MboFeatures>(hp::centre_price(mbo.rec), midnight);
  std::vector<std::int64_t> gt;
  std::vector<float> f_ns, p_ns, pred;
  gt.reserve(mbo.rec.size());
  f_ns.reserve(mbo.rec.size());
  p_ns.reserve(mbo.rec.size());
  pred.reserve(mbo.rec.size());
  std::array<double, hp::kMboIn> xd{};
  auto ns = [&](std::uint64_t a, std::uint64_t b) {
    return static_cast<float>(std::max(0.0, static_cast<double>(b - a) * cal.ns_per_tick - cal.overhead_ns));
  };

  std::vector<float> r_ns, m_ns;     // p split into building the row and running the model (attempted predictions only)
  r_ns.reserve(mbo.rec.size());
  m_ns.reserve(mbo.rec.size());
  std::uint64_t nan_rows = 0;
  // cold mode: before every kColdEvery-th prediction, write a buffer 4x the c7i L2 so the model has to
  // come back from L3. Only those predictions are kept, in <stem>.cold.json.
  constexpr std::size_t kColdEvery = 1000, kColdBytes = std::size_t{8} << 20;
  std::vector<std::uint64_t> evict(cold ? kColdBytes / 8 : 0);
  std::vector<float> cold_ns;
  std::uint64_t attempts = 0;

  std::uint64_t g0 = hp::ticks_start();
  for (const auto& r : mbo.rec) {
    if (!feat->apply(r)) continue;
    const std::uint64_t g1 = hp::ticks_end();
    const std::int64_t t = feat->t_ns();
    if (t >= open_ns && t < close_ns) {
      gt.push_back(t);
      f_ns.push_back(ns(g0, g1));
      float pv = 0.0f, pt = 0.0f;
      if (feat->mid2() != 0) {
        const bool flush = cold && attempts++ % kColdEvery == 0;
        if (flush) for (std::size_t i = 0; i < evict.size(); i += 8) evict[i] += 1;   // one write per 64-byte line
        const std::uint64_t q0 = hp::ticks_start();
        const bool ok = feat->row(needs_hist);
        const std::uint64_t q1 = hp::ticks_end();
        if (ok) {
          const auto x = feat->x();
          for (int i = 0; i < hp::kMboIn; ++i) xd[i] = static_cast<double>(static_cast<float>(x[i]));
          pv = static_cast<float>(predict(XRow(xd), HRow(feat->hist())));
        }
        const std::uint64_t q2 = hp::ticks_end();
        const float rt = ns(q0, q1), mt = ns(q1, q2);
        pt = rt + mt;
        r_ns.push_back(rt);
        m_ns.push_back(mt);
        if (flush) cold_ns.push_back(pt);
        if (ok) for (double v : xd) nan_rows += std::isnan(v) ? 1 : 0;   // after timing, outside the region
      }
      pred.push_back(pv);
      p_ns.push_back(pt);
    }
    g0 = hp::ticks_start();
  }
  if (nan_rows) {
    std::fprintf(stderr, "%s: %llu NaN feature values (the trees would send them right, LightGBM left)\n",
                 label.c_str(), static_cast<unsigned long long>(nan_rows));
    return 3;
  }

  if (cold) {
    nlohmann::json j;
    j["model"] = label;
    j["cold_samples"] = cold_ns.size();
    j["every"] = kColdEvery;
    j["evict_bytes"] = kColdBytes;
    j["cold_p_ns"] = {{"p50", pct(cold_ns, 0.5)}, {"p99", pct(cold_ns, 0.99)}, {"max", pct(cold_ns, 1.0)}};
    std::ofstream(stem + ".cold.json") << j.dump(2) << "\n";
    std::printf("%s cold: %zu samples, p50 %.0f ns, p99 %.0f ns\n", label.c_str(), cold_ns.size(), pct(cold_ns, 0.5),
                pct(cold_ns, 0.99));
    return 0;   // the warm outputs of this run are disturbed, so none are written
  }

  const hp::QueueResult q = hp::simulate_queue(gt, f_ns, p_ns);
  write_vec(stem + ".pred.f32", pred);
  write_vec(stem + ".f.f32", f_ns);
  write_vec(stem + ".p.f32", p_ns);
  write_vec(stem + ".src.u32", q.src);
  write_vec(stem + ".done.i64", q.done);
  std::vector<float> pv(r_ns.size());   // total p of every attempted prediction, zeros kept
  for (std::size_t i = 0; i < pv.size(); ++i) pv[i] = r_ns[i] + m_ns[i];
  nlohmann::json j;
  j["model"] = label;
  j["events"] = gt.size();
  j["predictions_run"] = q.src.size();
  j["max_lag_ns"] = q.max_lag_ns;
  j["ns_per_tick"] = cal.ns_per_tick;
  j["timer_overhead_ns"] = cal.overhead_ns;
  j["f_ns"] = {{"p50", pct(f_ns, 0.5)}, {"p99", pct(f_ns, 0.99)}, {"p999", pct(f_ns, 0.999)}};
  j["p_ns"] = {{"p50", pct(pv, 0.5)}, {"p99", pct(pv, 0.99)}, {"p999", pct(pv, 0.999)}};
  j["row_ns"] = {{"p50", pct(r_ns, 0.5)}, {"p99", pct(r_ns, 0.99)}, {"p999", pct(r_ns, 0.999)}};
  j["model_ns"] = {{"p50", pct(m_ns, 0.5)}, {"p99", pct(m_ns, 0.99)}, {"p999", pct(m_ns, 0.999)}};
#if defined(__x86_64__)
  j["arch"] = "x86_64";
#else
  j["arch"] = "arm64";
#endif
  std::ofstream(stem + ".json") << j.dump(2) << "\n";
  std::printf("%s: %zu events, %zu predictions run, p50 %.0f ns, p99 %.0f ns, features p50 %.0f ns\n", label.c_str(),
              gt.size(), q.src.size(), pct(pv, 0.5), pct(pv, 0.99), pct(f_ns, 0.5));
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  bool cold = false;
  std::vector<char*> args;
  for (int i = 0; i < argc; ++i) {
    if (std::string(argv[i]) == "--cold") cold = true;
    else args.push_back(argv[i]);
  }
  argc = static_cast<int>(args.size());
  argv = args.data();
  if (argc != 6 && argc != 7) {
    std::fprintf(stderr, "usage: %s <mbo.bin> <models_dir> <model> <horizon> <out_dir> [group] [--cold]\n", argv[0]);
    return 2;
  }
  const auto mbo = hp::load_recs<hp::MboRec>(argv[1], "MBO1");
  const std::string dir = argv[2], model = argv[3], h = argv[4];
  const std::string stem = std::string(argv[5]) + "/" + model + "_" + h;
  const std::string label = model + " " + h;
  auto file = [&](const std::string& kind) { return dir + "/" + kind + "_" + h + ".bin"; };
  const int group = argc == 7 ? std::stoi(argv[6]) : kDefaultGroup;   // trees walked at once (fast trees)

  if (model == "wmid") {
    std::ifstream in(dir + "/models.json");
    const auto m = nlohmann::json::parse(in);
    const hp::OneFeature w(m["weighted_mid_feature"].get<int>(), m["horizons"][h]["weighted_mid_beta"].get<double>());
    return run(mbo, [&](XRow x, HRow) { return w.raw(x); }, stem, label, false, cold);
  }
  if (model == "linear") {
    const hp::LinearModelT<hp::kMboIn> m(hp::load_model(file("linear"), hp::kMboIn));
    return run(mbo, [&](XRow x, HRow) { return m.raw(x); }, stem, label, false, cold);
  }
  for (const char* kind : {"trees_small", "trees_big"}) {
    if (model == kind) {
      const hp::FlatTreesT<hp::kMboIn> m(hp::load_model(file(kind), hp::kMboIn));
      return run(mbo, [&](XRow x, HRow) { return m.raw(x); }, stem, label, false, cold);
    }
    if (model == std::string(kind) + "_fast") {
      const auto f = hp::load_model(file(kind), hp::kMboIn);
      auto go = [&]<int G>() {
        const hp::FastTreesT<hp::kMboIn, G> m(f, /*hugepages=*/true);
        return run(mbo, [&](XRow x, HRow) { return m.raw(x); }, stem, label, false, cold);
      };
      switch (group) {
        case 4: return go.template operator()<4>();
        case 8: return go.template operator()<8>();
        case 16: return go.template operator()<16>();
        case 32: return go.template operator()<32>();
        default: std::fprintf(stderr, "group must be 4, 8, 16 or 32\n"); return 2;
      }
    }
    if (model == std::string(kind) + "_ptr") {
      const hp::PointerTreesT<hp::kMboIn> m(hp::load_model(file(kind), hp::kMboIn));
      return run(mbo, [&](XRow x, HRow) { return m.raw(x); }, stem, label, false, cold);
    }
  }
  if (model == "mlp_fast") {
    const int width = hp::mlp_width(file("mlp"));
    auto go = [&]<int W>() {
      auto m = std::make_unique<hp::MlpFast<W>>(file("mlp"));
      return run(mbo, [&](XRow x, HRow hh) { return m->raw(x, hh); }, stem, label, true, cold);
    };
    if (width == 32) return go.template operator()<32>();
    if (width == 64) return go.template operator()<64>();
    std::fprintf(stderr, "unsupported MLP width %d\n", width);
    return 2;
  }
  if (model == "mlp" || model == "mlp_f32") {
    const int width = hp::mlp_width(file("mlp"));          // 32 or 64, chosen on validation
    auto go = [&]<class T, int W>() {
      auto m = std::make_unique<hp::Mlp<T, W>>(file("mlp"));
      return run(mbo, [&](XRow x, HRow hh) { return m->raw(x, hh); }, stem, label, true, cold);
    };
    const bool f32 = model == "mlp_f32";
    if (width == 32) return f32 ? go.template operator()<float, 32>() : go.template operator()<double, 32>();
    if (width == 64) return f32 ? go.template operator()<float, 64>() : go.template operator()<double, 64>();
    std::fprintf(stderr, "unsupported MLP width %d\n", width);
    return 2;
  }
  std::fprintf(stderr, "unknown model %s\n", model.c_str());
  return 2;
}
