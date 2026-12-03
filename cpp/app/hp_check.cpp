// hp_check: run the inline hot path over stream.bin and print a fingerprint of every decision.
//
//   hp_check --model W1 --trees flat --range drop            hash + compare with Python (W0/W1 only)
//   hp_check --model W3 --trees pointer --range full
//
// Correctness driver only (design doc 1.9). Timing is replay_bench's job (Section 3).
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

#include <CLI11/CLI11.hpp>
#include <nlohmann/json.hpp>

#include "hp/formats.hpp"
#include "hp/hotpath.hpp"
#include "hp/model.hpp"

namespace {

struct Options {
  std::string data = HOTPATH_DATA_DIR, model = "W1", trees = "flat", range = "drop";
  bool hugepages = false;
};

template <class M>
int run(const Options& o, const hp::Events& st, const M& model, std::uint64_t first, std::uint64_t n) {
  const std::string ref_path = o.data + "/decisions_" + o.range + "_" + o.model + ".bin";
  hp::DecisionFile ref;
  const bool compare = std::filesystem::exists(ref_path);
  if (compare) ref = hp::load_decisions(ref_path);

  hp::InlineHotPath<M> hot(model);
  hp::DecisionHash h;
  std::uint64_t mismatches = 0, first_bad = 0;
  const auto t0 = std::chrono::steady_clock::now();
  for (std::uint64_t i = 0; i < n; ++i) {
    const hp::Decision d = hot.on_event(st.rec[first + i]);
    h.add(d);
    if (compare && !(d == ref.dec[i]) && mismatches++ == 0) first_bad = first + i;
  }
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("model %s, trees %s, range %s: %llu messages, decision hash %016llx, %.3f s (not a benchmark)\n",
              o.model.c_str(), o.trees.c_str(), o.range.c_str(), static_cast<unsigned long long>(n),
              static_cast<unsigned long long>(h.value()), secs);
  if (!compare) {
    std::printf("no Python reference for this model/range; compare hashes across tree layouts instead\n");
    return 0;
  }
  if (mismatches == 0) {
    std::printf("all %llu decisions identical to Python's quote_tick\n", static_cast<unsigned long long>(n));
    return 0;
  }
  std::printf("%llu decisions differ from Python; first at stream index %llu\n",
              static_cast<unsigned long long>(mismatches), static_cast<unsigned long long>(first_bad));
  return 1;
}

}  // namespace

int main(int argc, char** argv) {
  Options o;
  CLI::App app{"Run the inline hot path over stream.bin and fingerprint its decisions"};
  app.add_option("--data", o.data, "folder with the bridge files")->capture_default_str();
  app.add_option("--model", o.model, "W0, logistic, W1, W2 or W3")
      ->check(CLI::IsMember({"W0", "logistic", "W1", "W2", "W3"}))->capture_default_str();
  app.add_option("--trees", o.trees, "pointer (S0-S2) or flat (S3)")->check(CLI::IsMember({"pointer", "flat"}))->capture_default_str();
  app.add_option("--range", o.range, "open, drop or full")->check(CLI::IsMember({"open", "drop", "full"}))->capture_default_str();
  app.add_flag("--hugepages", o.hugepages, "flat trees on 2 MB transparent hugepages (Linux)");
  CLI11_PARSE(app, argc, argv);

  try {
    std::ifstream mf(o.data + "/manifest.json");
    const auto manifest = nlohmann::json::parse(mf);
    const auto& range = manifest["decisions"][o.range + "_W0"];
    const auto first = range["first_stream_index"].get<std::uint64_t>(), n = range["n"].get<std::uint64_t>();
    const auto st = hp::load_events(o.data + "/stream.bin", "HPST");

    if (o.model == "W0") return run(o, st, hp::NoModel{}, first, n);
    const auto f = hp::load_model(o.data + "/models/" + o.model + ".bin");
    if (o.model == "logistic") return run(o, st, hp::LinearModel(f), first, n);
    if (o.trees == "pointer") {
      const hp::PointerTrees t(f);
      std::printf("pointer trees: share of children right after their parent = %.3f\n", t.adjacency_ratio());
      return run(o, st, t, first, n);
    }
    return run(o, st, hp::FlatTrees(f, o.hugepages), first, n);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "hp_check: %s\n", e.what());
    return 2;
  }
}
