// Shared constants. The feature windows are CS3's, used by the 18 CS3 features (features.hpp).
#pragma once
#include <cstdint>

namespace hp {

inline constexpr int kNumFeatures = 18;

// Units: prices in $1e-6, times in microseconds after midnight.
inline constexpr std::int64_t kTickPx = 10'000;                 // one cent
inline constexpr std::int64_t kOpenUs = 34'200'000'000;         // 9:30
inline constexpr std::int64_t kCloseUs = 57'600'000'000;        // 16:00

// Feature windows (CS3)
inline constexpr std::int64_t kRetWindowsUs[3] = {100'000, 1'000'000, 10'000'000};
inline constexpr std::int64_t kFlowWindowsUs[2] = {1'000'000, 10'000'000};
inline constexpr std::int64_t kCountWindowUs = 1'000'000;
inline constexpr std::int64_t kVolHalfLifeUs = 30'000'000;
inline constexpr int kOfiQuoteWindows[3] = {1, 10, 100};
inline constexpr std::int64_t kOfiWindowsUs[2] = {100'000, 1'000'000};
inline constexpr int kOfi1sIndex = 1;                           // position of the 1 s window in kOfiWindowsUs

// EventRec kinds
inline constexpr std::uint8_t kKindQuote = 0;
inline constexpr std::uint8_t kKindTrade = 1;

}  // namespace hp
