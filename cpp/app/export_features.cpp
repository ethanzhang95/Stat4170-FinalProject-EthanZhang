// Export one day of MBO features for training and scoring (plan v10, Sections 2.2, 3.2).
//
//   hp_export <mbo.bin> <out_dir> <stride> <seed>
//
// Writes into out_dir:
//   groups_t.i64, groups_m.i64  every exchange event in market hours: its time (ns since the epoch) and
//                               bid + ask after it (1e-9 dollars, 0 without a two-sided book). Python
//                               builds every target from these.
//   groups_b.i64, groups_a.i64  best bid and best ask after each event (1e-9 dollars), for the queue race
//   groups_bc.i32, groups_ac.i32  number of orders resting at the best bid and best ask after each event
//   rows_g.u64                  for each exported row, the index of its event in groups_*
//   rows_x.f32                  the 52 features per row (float32, row-major)
//   rows_h.f32                  the event history per row (16 x 7, float32)
//   manifest.json               names, counts, source hash, stride, seed
// A row is exported for an event with a two-sided book when a hash of (seed, event index) is 0 modulo
// stride. stride 1 exports every event.
#include <chrono>
#include <cstdio>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "hp/mbo_features.hpp"

namespace {
std::uint64_t splitmix(std::uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

template <class T>
void write_vec(const std::string& path, const std::vector<T>& v) {
  std::ofstream f(path, std::ios::binary);
  f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(T)));
  if (!f) throw std::runtime_error("cannot write " + path);
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 5) {
    std::fprintf(stderr, "usage: %s <mbo.bin> <out_dir> <stride> <seed>\n", argv[0]);
    return 2;
  }
  const std::string out = argv[2];
  const std::uint64_t stride = std::stoull(argv[3]), seed = std::stoull(argv[4]);
  const auto mbo = hp::load_recs<hp::MboRec>(argv[1], "MBO1");
  if (mbo.rec.empty()) return 1;

  // New York midnight in UTC ns. Every day used is in August or July 2026 (EDT, UTC-4). Taken from the
  // middle record: the file starts with a book snapshot whose records keep the orders' original
  // timestamps, which can be from the day before.
  constexpr std::int64_t kDayNs = 86'400'000'000'000, kEdtNs = 4 * 3'600'000'000'000;
  const std::int64_t mid_ts = static_cast<std::int64_t>(mbo.rec[mbo.rec.size() / 2].ts_event);
  const std::int64_t midnight = (mid_ts - kEdtNs) / kDayNs * kDayNs + kEdtNs;
  const std::int64_t open_ns = midnight + hp::kOpenUs * 1000, close_ns = midnight + hp::kCloseUs * 1000;

  auto f = std::make_unique<hp::MboFeatures>(hp::centre_price(mbo.rec), midnight);
  std::vector<std::int64_t> gt, gm, gb, ga;
  std::vector<std::int32_t> gbc, gac;
  std::vector<std::uint64_t> rg;
  std::vector<float> rx, rh;
  const std::uint32_t instrument = mbo.rec.front().instrument_id;

  const auto t0 = std::chrono::steady_clock::now();
  for (const auto& r : mbo.rec) {
    if (r.instrument_id != instrument) {
      std::fprintf(stderr, "more than one instrument in %s\n", argv[1]);
      return 1;
    }
    if (!f->apply(r)) continue;
    const std::int64_t t = f->t_ns();
    if (t < open_ns || t >= close_ns) continue;
    const std::uint64_t g = gt.size();
    gt.push_back(t);
    gm.push_back(f->mid2());
    gb.push_back(f->book().best_bid_px());
    ga.push_back(f->book().best_ask_px());
    std::int32_t bc = 0, ac = 0;
    f->book().bids(1, [&](int, std::int64_t, const hp::Book::Level& L) { bc = L.count; });
    f->book().asks(1, [&](int, std::int64_t, const hp::Book::Level& L) { ac = L.count; });
    gbc.push_back(bc);
    gac.push_back(ac);
    if (f->mid2() == 0 || splitmix(seed ^ splitmix(g)) % stride != 0) continue;
    if (!f->row()) continue;
    rg.push_back(g);
    for (double v : f->x()) rx.push_back(static_cast<float>(v));
    for (float v : f->hist()) rh.push_back(v);
  }
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  write_vec(out + "/groups_t.i64", gt);
  write_vec(out + "/groups_m.i64", gm);
  write_vec(out + "/groups_b.i64", gb);
  write_vec(out + "/groups_a.i64", ga);
  write_vec(out + "/groups_bc.i32", gbc);
  write_vec(out + "/groups_ac.i32", gac);
  write_vec(out + "/rows_g.u64", rg);
  write_vec(out + "/rows_x.f32", rx);
  write_vec(out + "/rows_h.f32", rh);

  nlohmann::json m;
  std::vector<std::string> names = {"spread", "imbalance", "ret_100ms", "ret_1s", "ret_10s", "flow_1s", "flow_10s",
                                    "trades_1s", "vol_30s", "ofi_1q", "ofi_10q", "ofi_100q", "ofi_100ms",
                                    "ofi_1s_time", "ofi_1s_norm", "wmid_dev", "ms_since_move", "trade_imb_1s"};
  for (const char* n : hp::MboFeatures::kBookNames) names.emplace_back(n);
  m["features"] = names;
  m["history"] = {{"length", hp::MboFeatures::kHist}, {"fields", std::vector<std::string>(
      std::begin(hp::MboFeatures::kHistNames), std::end(hp::MboFeatures::kHistNames))}};
  m["n_groups"] = gt.size();
  m["n_rows"] = rg.size();
  m["stride"] = stride;
  m["seed"] = seed;
  m["source"] = argv[1];
  m["source_hash"] = mbo.src_hash;
  m["ny_midnight_ns"] = midnight;
  m["records"] = mbo.rec.size();
  m["seconds"] = secs;
  std::ofstream(out + "/manifest.json") << m.dump(2) << "\n";
  std::printf("%s: %zu records, %zu events in hours, %zu rows, %.1f s\n", argv[1], mbo.rec.size(), gt.size(),
              rg.size(), secs);
  return 0;
}
