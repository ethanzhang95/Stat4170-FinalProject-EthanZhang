// Shared constants. Every value here mirrors the Python side (engine.py CFG, main.py) and is
// checked against data/bridge/manifest.json by tests/test_formats.cpp.
#pragma once
#include <cstdint>

namespace hp {

inline constexpr int kNumFeatures = 18;

// Units: prices in $1e-6, times in microseconds after midnight.
inline constexpr std::int64_t kPx = 1'000'000;
inline constexpr std::int64_t kTickPx = 10'000;                 // one cent
inline constexpr std::int64_t kOpenUs = 34'200'000'000;         // 9:30
inline constexpr std::int64_t kCloseUs = 57'600'000'000;        // 16:00

// Feature windows (engine.py CFG)
inline constexpr std::int64_t kRetWindowsUs[3] = {100'000, 1'000'000, 10'000'000};
inline constexpr std::int64_t kFlowWindowsUs[2] = {1'000'000, 10'000'000};
inline constexpr std::int64_t kCountWindowUs = 1'000'000;
inline constexpr std::int64_t kVolHalfLifeUs = 30'000'000;
inline constexpr int kOfiQuoteWindows[3] = {1, 10, 100};
inline constexpr std::int64_t kOfiWindowsUs[2] = {100'000, 1'000'000};
inline constexpr int kOfi1sIndex = 1;                           // position of the 1 s window in kOfiWindowsUs

// Strategy (main.py: QUOTE_OFFSET, INVENTORY_SKEW, MAX_INVENTORY, ORDER_SIZE)
inline constexpr std::int64_t kOffsetPx = 10'000;
inline constexpr std::int64_t kSkewPxPerShare = 10'000;
inline constexpr std::int32_t kMaxInventory = 20;
inline constexpr std::int32_t kOrderSize = 1;

// Message kinds in events.bin / stream.bin
inline constexpr std::uint8_t kKindQuote = 0;
inline constexpr std::uint8_t kKindTrade = 1;
inline constexpr std::uint8_t kKindFill = 2;

// Decision.pred_seq when no prediction is held
inline constexpr std::uint64_t kNoPred = ~std::uint64_t{0};

}  // namespace hp
