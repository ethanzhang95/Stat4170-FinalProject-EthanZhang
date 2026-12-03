// Helpers shared by the tests: where the bridge files are, and skipping cleanly when they are absent
// (the files are derived from the licensed tape, so a fresh clone does not have them).
#pragma once
#include <filesystem>
#include <fstream>
#include <string>

#include <catch2/catch_test_macros.hpp>
#include <nlohmann/json.hpp>

namespace test {

inline std::string data_dir() {
  if (const char* env = std::getenv("HOTPATH_DATA_DIR")) return env;
  return HOTPATH_DATA_DIR;
}
inline std::string data(const std::string& name) { return data_dir() + "/" + name; }
inline bool have_data() { return std::filesystem::exists(data("manifest.json")) && std::filesystem::exists(data("stream.bin")); }

inline const nlohmann::json& manifest() {
  static const nlohmann::json m = [] {
    std::ifstream f(data("manifest.json"));
    return nlohmann::json::parse(f);
  }();
  return m;
}

}  // namespace test

#define REQUIRE_BRIDGE_DATA()                                                                       \
  do {                                                                                              \
    if (!test::have_data()) SKIP("no bridge files in " << test::data_dir() << ": run python/bridge/export.py"); \
  } while (0)
