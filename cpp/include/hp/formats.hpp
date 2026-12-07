// Binary files written by python/bridge/formats.py. Layouts must match the numpy dtypes there
// exactly; the static_asserts below pin every size and offset.
//
// Loading rules (design doc 1.3):
//  - events.bin and stream.bin are memory-mapped and read in place. Their 32-byte header keeps every
//    56-byte record 8-byte aligned.
//  - Model and reference files have sections that are NOT 8-byte aligned (tree nodes start at
//    40 + 4*(n_trees+1) bytes, reference m2 follows an n-byte bool array). Reading those through
//    typed pointers would be undefined behaviour, so they are memcpy'd into owned vectors.
// Everything here runs at load time and may throw hp::FormatError.
#pragma once
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "hp/constants.hpp"

namespace hp {

static_assert(std::endian::native == std::endian::little, "files are little-endian");

struct FormatError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

inline constexpr std::uint32_t kFormatVersion = 1;

// ------------------------------------------------------------------ on-disk records
struct EventHeader {            // "<4sIQQQ"
  char magic[4];
  std::uint32_t version;
  std::uint64_t count, tape_hash, reserved;
};
static_assert(sizeof(EventHeader) == 32);

struct EventRec {               // EVENT_DTYPE
  std::uint64_t seq;
  std::int64_t t_us, p1, p2, s1, s2;
  std::uint8_t kind, flags;
  std::uint8_t pad[6];
};
static_assert(sizeof(EventRec) == 56);
static_assert(offsetof(EventRec, seq) == 0 && offsetof(EventRec, t_us) == 8 && offsetof(EventRec, p1) == 16 &&
              offsetof(EventRec, p2) == 24 && offsetof(EventRec, s1) == 32 && offsetof(EventRec, s2) == 40 &&
              offsetof(EventRec, kind) == 48 && offsetof(EventRec, flags) == 49);

struct ModelHeader {            // "<4sIIIIIdd"
  char magic[4];
  std::uint32_t version, kind, n_features, n_trees, n_nodes;
  double cutoff_raw, fire_rate;
};
static_assert(sizeof(ModelHeader) == 40 && offsetof(ModelHeader, cutoff_raw) == 24);

struct NodeRec {                // NODE_DTYPE
  std::int32_t feature, left, right, pad;
  double value;
};
static_assert(sizeof(NodeRec) == 24 && offsetof(NodeRec, value) == 16);

struct RefHeader {              // "<4sIQQII"
  char magic[4];
  std::uint32_t version;
  std::uint64_t n_rows, first_seq;
  std::uint32_t n_features, n_models;
};
static_assert(sizeof(RefHeader) == 32);

struct SampleHeader {           // "<4sIQII8x"
  char magic[4];
  std::uint32_t version;
  std::uint64_t n_rows;
  std::uint32_t n_features, n_models;
  std::uint8_t pad[8];
};
static_assert(sizeof(SampleHeader) == 32);

struct DecHeader {              // "<4sIQQII"
  char magic[4];
  std::uint32_t version;
  std::uint64_t n, first;
  std::uint32_t model_id, reserved;
};
static_assert(sizeof(DecHeader) == 32);

// One decision per stream message. Matches DECISION_DTYPE. Canonical form: a side that is off has
// price 0, padding is zero, pred_seq is kNoPred when no prediction is held.
struct Decision {
  std::int64_t bid_px, ask_px;
  std::uint64_t pred_seq;
  std::int32_t inv;
  std::int8_t shift;
  std::uint8_t flags;
  std::uint8_t pad[2];
  bool operator==(const Decision&) const = default;
};
static_assert(sizeof(Decision) == 32);
static_assert(offsetof(Decision, pred_seq) == 16 && offsetof(Decision, inv) == 24 &&
              offsetof(Decision, shift) == 28 && offsetof(Decision, flags) == 29);
inline constexpr std::uint8_t kBidOn = 1, kAskOn = 2, kBidSent = 4, kAskSent = 8, kBidCxl = 16, kAskCxl = 32;

// ------------------------------------------------------------------ read-only memory map
class MappedFile {
 public:
  MappedFile() = default;
  explicit MappedFile(const std::string& path) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw FormatError("cannot open " + path);
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
      ::close(fd);
      throw FormatError("cannot stat " + path);
    }
    size_ = static_cast<std::size_t>(st.st_size);
    int flags = MAP_PRIVATE;
#ifdef MAP_POPULATE
    flags |= MAP_POPULATE;      // fault every page in now, not during timing
#endif
    void* p = ::mmap(nullptr, size_, PROT_READ, flags, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) throw FormatError("cannot mmap " + path);
    data_ = static_cast<const std::byte*>(p);
  }
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;
  MappedFile(MappedFile&& o) noexcept : data_(std::exchange(o.data_, nullptr)), size_(std::exchange(o.size_, 0)) {}
  MappedFile& operator=(MappedFile&& o) noexcept {
    if (this != &o) {
      unmap();
      data_ = std::exchange(o.data_, nullptr);
      size_ = std::exchange(o.size_, 0);
    }
    return *this;
  }
  ~MappedFile() { unmap(); }

  const std::byte* data() const { return data_; }
  std::size_t size() const { return size_; }

 private:
  void unmap() {
    if (data_) ::munmap(const_cast<std::byte*>(data_), size_);
    data_ = nullptr;
  }
  const std::byte* data_ = nullptr;
  std::size_t size_ = 0;
};

// Copy `count` values of T starting at byte `offset` (no alignment assumption).
template <class T>
std::vector<T> copy_out(const MappedFile& f, std::size_t offset, std::size_t count) {
  if (offset + count * sizeof(T) > f.size()) throw FormatError("section runs past end of file");
  std::vector<T> out(count);
  if (count) std::memcpy(out.data(), f.data() + offset, count * sizeof(T));
  return out;
}

inline void check_magic(const char (&got)[4], const char* want, std::uint32_t version, const std::string& path) {
  if (std::memcmp(got, want, 4) != 0) throw FormatError(path + ": wrong magic, expected " + want);
  if (version != kFormatVersion) throw FormatError(path + ": unsupported version " + std::to_string(version));
}

template <class H>
H read_header(const MappedFile& f, const std::string& path) {
  if (f.size() < sizeof(H)) throw FormatError(path + ": file shorter than its header");
  H h;
  std::memcpy(&h, f.data(), sizeof(H));
  return h;
}

// ------------------------------------------------------------------ events.bin / stream.bin
struct Events {
  MappedFile file;
  std::span<const EventRec> rec;
  std::uint64_t tape_hash = 0;
};

// magic "HPEV" for events.bin, "HPST" for stream.bin
inline Events load_events(const std::string& path, const char* magic) {
  Events ev;
  ev.file = MappedFile(path);
  auto h = read_header<EventHeader>(ev.file, path);
  check_magic(h.magic, magic, h.version, path);
  if (ev.file.size() != sizeof(EventHeader) + h.count * sizeof(EventRec))
    throw FormatError(path + ": size does not match the record count");
  static_assert(sizeof(EventHeader) % alignof(EventRec) == 0);
  ev.rec = {reinterpret_cast<const EventRec*>(ev.file.data() + sizeof(EventHeader)), h.count};
  ev.tape_hash = h.tape_hash;
  return ev;
}

// ------------------------------------------------------------------ models
struct ModelFile {
  std::uint32_t kind = 0, n_features = 0;   // kind 0 = linear, 1 = trees
  double cutoff_raw = 0, fire_rate = 0;
  std::vector<double> w;                    // linear
  double b = 0;
  std::vector<std::uint32_t> offsets;       // trees: tree k is nodes[offsets[k] .. offsets[k+1])
  std::vector<NodeRec> nodes;
};

// n_features: 18 for the CS3 tape models, MboFeatures::kNumAll for the MBO models.
inline ModelFile load_model(const std::string& path, std::uint32_t n_features = kNumFeatures) {
  MappedFile f(path);
  auto h = read_header<ModelHeader>(f, path);
  check_magic(h.magic, "HPMD", h.version, path);
  if (h.n_features != n_features) throw FormatError(path + ": wrong feature count");
  ModelFile m;
  m.kind = h.kind;
  m.n_features = h.n_features;
  m.cutoff_raw = h.cutoff_raw;
  m.fire_rate = h.fire_rate;
  std::size_t off = sizeof(ModelHeader);
  if (h.kind == 0) {
    m.w = copy_out<double>(f, off, h.n_features);
    off += 8 * h.n_features;
    m.b = copy_out<double>(f, off, 1)[0];
    off += 8;
  } else if (h.kind == 1) {
    m.offsets = copy_out<std::uint32_t>(f, off, h.n_trees + 1);
    off += 4 * (h.n_trees + 1);
    m.nodes = copy_out<NodeRec>(f, off, h.n_nodes);
    off += sizeof(NodeRec) * h.n_nodes;
    if (m.offsets.front() != 0 || m.offsets.back() != h.n_nodes) throw FormatError(path + ": bad tree offsets");
  } else {
    throw FormatError(path + ": unknown model kind");
  }
  if (off != f.size()) throw FormatError(path + ": trailing bytes");
  return m;
}

// ------------------------------------------------------------------ reference outputs (tests only)
struct Reference {
  std::uint64_t first_seq = 0, n = 0;
  std::uint32_t n_features = 0, n_models = 0;
  std::vector<std::uint8_t> has_mid;
  std::vector<std::int64_t> m2;
  std::vector<double> X, raw;               // row-major
};

inline Reference load_reference(const std::string& path) {
  MappedFile f(path);
  auto h = read_header<RefHeader>(f, path);
  check_magic(h.magic, "HPRF", h.version, path);
  Reference r;
  r.first_seq = h.first_seq;
  r.n = h.n_rows;
  r.n_features = h.n_features;
  r.n_models = h.n_models;
  std::size_t off = sizeof(RefHeader);
  r.has_mid = copy_out<std::uint8_t>(f, off, r.n);
  off += r.n;
  r.m2 = copy_out<std::int64_t>(f, off, r.n);
  off += 8 * r.n;
  r.X = copy_out<double>(f, off, r.n * r.n_features);
  off += 8 * r.n * r.n_features;
  r.raw = copy_out<double>(f, off, r.n * r.n_models);
  off += 8 * r.n * r.n_models;
  if (off != f.size()) throw FormatError(path + ": trailing bytes");
  return r;
}

struct Sample {
  std::uint64_t n = 0;
  std::uint32_t n_features = 0, n_models = 0;
  std::vector<std::uint64_t> seq;
  std::vector<double> X, raw;
};

inline Sample load_sample(const std::string& path) {
  MappedFile f(path);
  auto h = read_header<SampleHeader>(f, path);
  check_magic(h.magic, "HPRS", h.version, path);
  Sample s;
  s.n = h.n_rows;
  s.n_features = h.n_features;
  s.n_models = h.n_models;
  std::size_t off = sizeof(SampleHeader);
  s.seq = copy_out<std::uint64_t>(f, off, s.n);
  off += 8 * s.n;
  s.X = copy_out<double>(f, off, s.n * s.n_features);
  off += 8 * s.n * s.n_features;
  s.raw = copy_out<double>(f, off, s.n * s.n_models);
  off += 8 * s.n * s.n_models;
  if (off != f.size()) throw FormatError(path + ": trailing bytes");
  return s;
}

struct DecisionFile {
  std::uint64_t first = 0;                  // stream index of the first decision
  std::uint32_t model_id = 0;
  std::vector<Decision> dec;
};

inline DecisionFile load_decisions(const std::string& path) {
  MappedFile f(path);
  auto h = read_header<DecHeader>(f, path);
  check_magic(h.magic, "HPDC", h.version, path);
  if (f.size() != sizeof(DecHeader) + h.n * sizeof(Decision)) throw FormatError(path + ": size mismatch");
  DecisionFile d;
  d.first = h.first;
  d.model_id = h.model_id;
  d.dec = copy_out<Decision>(f, sizeof(DecHeader), h.n);
  return d;
}

}  // namespace hp
