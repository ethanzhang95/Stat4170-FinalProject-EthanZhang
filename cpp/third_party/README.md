# Vendored third-party headers

Copied unchanged from the upstream release so builds on EC2 don't depend on GitHub.

| Library | Version | Source | License | SHA-256 of the header |
|---|---|---|---|---|
| CLI11 | v2.4.2 | https://github.com/CLIUtils/CLI11/releases/download/v2.4.2/CLI11.hpp | BSD-3-Clause (`CLI11/LICENSE`) | 3935283e4c9db7089ed304476dbab2805c9311c41b125a55e92da4659df0d660 |
| nlohmann/json | v3.11.3 | https://github.com/nlohmann/json/releases/download/v3.11.3/json.hpp | MIT (`nlohmann/LICENSE.MIT`) | 9bea4c8066ef4a1c206b2be5a36302f8926f7fdc6087af5d20b417d0cf103ea6 |

Both are used only by the apps and tests (flag parsing, reading `manifest.json`), never by the hot-path headers in `include/hp/`.
