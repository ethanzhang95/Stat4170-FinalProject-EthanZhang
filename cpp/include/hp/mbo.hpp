// Databento MBO records and an order book built from them (plan v10, Section 2.1).
//
// Records are Databento's own C structs, copied unchanged into data/mbo_bin/*.bin by
// python/mbo/convert.py behind a 32-byte header (the same layout as EventHeader). The book follows
// python/mbo/book.py, which matches Databento's MBP-10 at every update of Aug 12 2026:
//   A add, C cancel (size = shares removed), M modify (new price and size), R clear,
//   T trade and F fill leave the book alone (the resting order's reduction arrives as its own C).
//
// Hot-path rules: everything is allocated in the constructor. apply() never allocates, never throws.
// Price levels live in a fixed window of kWindow ticks around a centre price. Orders outside the
// window (stub quotes far from the market) are tracked but don't appear in any level, which can't
// matter for the top 10 levels while the market stays inside the window ($655 wide).
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <vector>

#include "hp/formats.hpp"

namespace hp {

// ------------------------------------------------------------------ on-disk records (Databento DBN)
struct MboRec {
  std::uint8_t length, rtype;
  std::uint16_t publisher_id;
  std::uint32_t instrument_id;
  std::uint64_t ts_event;       // exchange time, ns since the epoch
  std::uint64_t order_id;
  std::int64_t price;           // 1e-9 dollars
  std::uint32_t size;
  std::uint8_t flags, channel_id;
  char action, side;
  std::uint64_t ts_recv;
  std::int32_t ts_in_delta;
  std::uint32_t sequence;
};
static_assert(sizeof(MboRec) == 56);
static_assert(offsetof(MboRec, ts_event) == 8 && offsetof(MboRec, order_id) == 16 && offsetof(MboRec, price) == 24 &&
              offsetof(MboRec, size) == 32 && offsetof(MboRec, flags) == 36 && offsetof(MboRec, action) == 38 &&
              offsetof(MboRec, side) == 39 && offsetof(MboRec, ts_recv) == 40 && offsetof(MboRec, sequence) == 52);

struct Mbp10Level {
  std::int64_t bid_px, ask_px;
  std::uint32_t bid_sz, ask_sz, bid_ct, ask_ct;
};
static_assert(sizeof(Mbp10Level) == 32);

struct Mbp10Rec {
  std::uint8_t length, rtype;
  std::uint16_t publisher_id;
  std::uint32_t instrument_id;
  std::uint64_t ts_event;
  std::int64_t price;
  std::uint32_t size;
  char action, side;
  std::uint8_t flags, depth;
  std::uint64_t ts_recv;
  std::int32_t ts_in_delta;
  std::uint32_t sequence;
  Mbp10Level lv[10];
};
static_assert(sizeof(Mbp10Rec) == 368);
static_assert(offsetof(Mbp10Rec, action) == 28 && offsetof(Mbp10Rec, flags) == 30 &&
              offsetof(Mbp10Rec, sequence) == 44 && offsetof(Mbp10Rec, lv) == 48);

inline constexpr std::uint8_t kFLast = 1u << 7;                      // last record of an exchange event
inline constexpr std::int64_t kUndefPrice = std::numeric_limits<std::int64_t>::max();
inline constexpr std::int64_t kPxTick = 10'000'000;                  // $0.01 in 1e-9 dollars

template <class R>
struct RecFile {
  MappedFile file;
  std::span<const R> rec;
  std::uint64_t src_hash = 0;
};

// magic "MBO1" (MboRec) or "MP10" (Mbp10Rec)
template <class R>
RecFile<R> load_recs(const std::string& path, const char* magic) {
  RecFile<R> f;
  f.file = MappedFile(path);
  auto h = read_header<EventHeader>(f.file, path);
  check_magic(h.magic, magic, h.version, path);
  if (f.file.size() != sizeof(EventHeader) + h.count * sizeof(R))
    throw FormatError(path + ": size does not match the record count");
  static_assert(sizeof(EventHeader) % alignof(R) == 0);
  f.rec = {reinterpret_cast<const R*>(f.file.data() + sizeof(EventHeader)), h.count};
  f.src_hash = h.tape_hash;
  return f;
}

// A centre for the price window: the median price of a sample of add records. Load time only.
inline std::int64_t centre_price(std::span<const MboRec> recs) {
  std::vector<std::int64_t> px;
  for (std::size_t i = 0; i < recs.size(); i += 97)
    if (recs[i].action == 'A' && recs[i].price != kUndefPrice) px.push_back(recs[i].price);
  if (px.empty()) throw FormatError("no add records to centre the price window on");
  std::nth_element(px.begin(), px.begin() + px.size() / 2, px.end());
  return px[px.size() / 2];
}

// ------------------------------------------------------------------ the book
class Book {
 public:
  static constexpr std::int32_t kWindow = 1 << 16;    // price levels per side, in ticks
  static constexpr std::int32_t kNone = -1;

  struct Level {
    std::int64_t size = 0;
    std::int32_t count = 0;
    std::int32_t head = kNone, tail = kNone;          // FIFO of orders, oldest first
  };

  explicit Book(std::int64_t centre_px, std::size_t max_orders = 1u << 20)
      : base_(centre_px / kPxTick - kWindow / 2),
        bids_(kWindow), asks_(kWindow), orders_(max_orders), slots_(std::bit_ceil(2 * max_orders)) {
    mask_ = slots_.size() - 1;
    clear();
  }

  void clear() noexcept {
    std::fill(bids_.begin(), bids_.end(), Level{});
    std::fill(asks_.begin(), asks_.end(), Level{});
    std::fill(slots_.begin(), slots_.end(), kNone);
    free_ = kNone;
    for (std::int32_t i = static_cast<std::int32_t>(orders_.size()) - 1; i >= 0; --i) {
      orders_[i].next = free_;
      free_ = i;
    }
    live_ = 0;
    best_bid_ = best_ask_ = kNone;
  }

  // Apply one MBO record. Returns false only if the order pool is full (then the record is dropped
  // and the book is wrong from here on; the caller must treat that as fatal).
  bool apply(const MboRec& r) noexcept {
    switch (r.action) {
      case 'A': return add(r.order_id, r.side, r.price, r.size);
      case 'C': cancel(r.order_id, r.size); return true;
      case 'M': return modify(r.order_id, r.side, r.price, r.size);
      case 'R': clear(); return true;
      default: return true;                            // T, F, N
    }
  }

  // Best prices (kUndefPrice when a side is empty) and the level at depth d (0 = best).
  std::int64_t best_bid_px() const noexcept { return best_bid_ == kNone ? kUndefPrice : px_of(best_bid_); }
  std::int64_t best_ask_px() const noexcept { return best_ask_ == kNone ? kUndefPrice : px_of(best_ask_); }

  // Walk up to n non-empty levels from the best outward. f(depth, price, const Level&).
  template <class F>
  void bids(int n, F&& f) const noexcept {
    int d = 0;
    for (std::int32_t i = best_bid_; i >= 0 && d < n; --i)
      if (bids_[i].count > 0) f(d++, px_of(i), bids_[i]);
  }
  template <class F>
  void asks(int n, F&& f) const noexcept {
    int d = 0;
    if (best_ask_ == kNone) return;
    for (std::int32_t i = best_ask_; i < kWindow && d < n; ++i)
      if (asks_[i].count > 0) f(d++, px_of(i), asks_[i]);
  }

  // Size of the oldest order at the best bid / ask (0 if the side is empty).
  std::uint32_t front_bid_size() const noexcept { return best_bid_ == kNone ? 0 : orders_[bids_[best_bid_].head].size; }
  std::uint32_t front_ask_size() const noexcept { return best_ask_ == kNone ? 0 : orders_[asks_[best_ask_].head].size; }

  std::size_t live_orders() const noexcept { return live_; }
  std::uint64_t unknown_cancels() const noexcept { return unknown_; }

 private:
  struct Order {
    std::uint64_t id = 0;
    std::int64_t price = 0;
    std::uint32_t size = 0;
    std::int32_t level = kNone;        // index in the window, or kNone if outside it
    std::int32_t prev = kNone, next = kNone;
    char side = 0;
  };

  std::int64_t px_of(std::int32_t i) const noexcept { return (base_ + i) * kPxTick; }
  std::int32_t idx_of(std::int64_t px) const noexcept {
    const std::int64_t i = px / kPxTick - base_;
    return (i >= 0 && i < kWindow) ? static_cast<std::int32_t>(i) : kNone;
  }
  std::vector<Level>& side_levels(char s) noexcept { return s == 'B' ? bids_ : asks_; }

  // --- order id -> pool index: open addressing, linear probing, backward-shift deletion
  std::size_t home(std::uint64_t id) const noexcept { return (id * 0x9E3779B97F4A7C15ull) >> 20 & mask_; }
  std::int32_t find(std::uint64_t id) const noexcept {
    for (std::size_t s = home(id);; s = (s + 1) & mask_) {
      const std::int32_t o = slots_[s];
      if (o == kNone) return kNone;
      if (orders_[o].id == id) return o;
    }
  }
  void insert_slot(std::int32_t o) noexcept {
    std::size_t s = home(orders_[o].id);
    while (slots_[s] != kNone) s = (s + 1) & mask_;
    slots_[s] = o;
  }
  void erase_slot(std::uint64_t id) noexcept {
    std::size_t s = home(id);
    while (orders_[slots_[s]].id != id) s = (s + 1) & mask_;
    for (std::size_t j = (s + 1) & mask_; slots_[j] != kNone; j = (j + 1) & mask_) {
      const std::size_t h = home(orders_[slots_[j]].id);
      // move slots_[j] back into the hole at s if its home is not in (s, j]
      if (((j - h) & mask_) >= ((j - s) & mask_)) {
        slots_[s] = slots_[j];
        s = j;
      }
    }
    slots_[s] = kNone;
  }

  // --- level FIFO
  void link(std::int32_t o) noexcept {
    Order& x = orders_[o];
    x.level = idx_of(x.price);
    x.prev = x.next = kNone;
    if (x.level == kNone) return;
    Level& L = side_levels(x.side)[x.level];
    x.prev = L.tail;
    if (L.tail != kNone) orders_[L.tail].next = o; else L.head = o;
    L.tail = o;
    L.size += x.size;
    if (L.count++ == 0) {
      if (x.side == 'B') { if (best_bid_ == kNone || x.level > best_bid_) best_bid_ = x.level; }
      else if (best_ask_ == kNone || x.level < best_ask_) best_ask_ = x.level;
    }
  }
  void unlink(std::int32_t o) noexcept {
    Order& x = orders_[o];
    if (x.level == kNone) return;
    Level& L = side_levels(x.side)[x.level];
    if (x.prev != kNone) orders_[x.prev].next = x.next; else L.head = x.next;
    if (x.next != kNone) orders_[x.next].prev = x.prev; else L.tail = x.prev;
    L.size -= x.size;
    if (--L.count == 0) {
      if (x.side == 'B' && x.level == best_bid_) {
        while (best_bid_ >= 0 && bids_[best_bid_].count == 0) --best_bid_;
        if (best_bid_ < 0) best_bid_ = kNone;
      } else if (x.side == 'A' && x.level == best_ask_) {
        while (best_ask_ < kWindow && asks_[best_ask_].count == 0) ++best_ask_;
        if (best_ask_ >= kWindow) best_ask_ = kNone;
      }
    }
    x.level = kNone;
  }

  bool add(std::uint64_t id, char side, std::int64_t px, std::uint32_t size) noexcept {
    if (free_ == kNone) return false;
    const std::int32_t o = free_;
    free_ = orders_[o].next;
    orders_[o] = Order{id, px, size, kNone, kNone, kNone, side};
    insert_slot(o);
    link(o);
    ++live_;
    return true;
  }
  void cancel(std::uint64_t id, std::uint32_t size) noexcept {
    const std::int32_t o = find(id);
    if (o == kNone) { ++unknown_; return; }
    Order& x = orders_[o];
    const std::uint32_t take = std::min(size, x.size);
    if (take < x.size) {                     // partial cancel keeps its place in line
      x.size -= take;
      if (x.level != kNone) side_levels(x.side)[x.level].size -= take;
      return;
    }
    unlink(o);
    erase_slot(id);
    x.next = free_;
    free_ = o;
    --live_;
  }
  bool modify(std::uint64_t id, char side, std::int64_t px, std::uint32_t size) noexcept {
    const std::int32_t o = find(id);
    if (o == kNone) return add(id, side, px, size);
    Order& x = orders_[o];
    if (px == x.price && size <= x.size) {   // a size cut at the same price keeps its place
      if (x.level != kNone) side_levels(x.side)[x.level].size -= x.size - size;
      x.size = size;
      return true;
    }
    unlink(o);                                // a new price or a bigger size goes to the back
    x.price = px;
    x.size = size;
    link(o);
    return true;
  }

  std::int64_t base_;                         // tick number of window index 0
  std::vector<Level> bids_, asks_;
  std::vector<Order> orders_;
  std::vector<std::int32_t> slots_;
  std::size_t mask_ = 0, live_ = 0;
  std::int32_t free_ = kNone, best_bid_ = kNone, best_ask_ = kNone;
  std::uint64_t unknown_ = 0;
};

}  // namespace hp
