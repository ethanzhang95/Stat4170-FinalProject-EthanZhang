// Binary file helpers: the model files written by python/mbo/model_file.py, plus the memory map and
// header checks that the MBO record files use (mbo.hpp). Layouts must match the Python side exactly;
// the static_asserts below pin every size and offset.
//
// Loading rules:
//  - Record files are memory-mapped and read in place. Their 32-byte header keeps every record
//    8-byte aligned.
//  - Model files have sections that are NOT 8-byte aligned (tree nodes start at 40 + 4*(n_trees+1)
//    bytes). Reading those through typed pointers would be undefined behaviour, so they are memcpy'd
//    into owned vectors.
// Everything here runs at load time and may throw hp::FormatError.
#pragma once
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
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
struct EventHeader {            // "<4sIQQQ": the 32-byte header of the MBO record files
  char magic[4];
  std::uint32_t version;
  std::uint64_t count, tape_hash, reserved;
};
static_assert(sizeof(EventHeader) == 32);

// One quote or trade for the 18 CS3 features (FeatureState). MboFeatures builds these in memory.
struct EventRec {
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
  double cutoff_raw, fire_rate;   // always 0, kept so the file layout stays the same
};
static_assert(sizeof(ModelHeader) == 40 && offsetof(ModelHeader, cutoff_raw) == 24);

struct NodeRec {                // NODE_DTYPE
  std::int32_t feature, left, right, pad;
  double value;
};
static_assert(sizeof(NodeRec) == 24 && offsetof(NodeRec, value) == 16);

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

// ------------------------------------------------------------------ models
struct ModelFile {
  std::uint32_t kind = 0, n_features = 0;   // kind 0 = linear, 1 = trees
  std::vector<double> w;                    // linear
  double b = 0;
  std::vector<std::uint32_t> offsets;       // trees: tree k is nodes[offsets[k] .. offsets[k+1])
  std::vector<NodeRec> nodes;
};

// n_features: the feature count the caller expects (MboFeatures::kNumAll).
inline ModelFile load_model(const std::string& path, std::uint32_t n_features) {
  MappedFile f(path);
  auto h = read_header<ModelHeader>(f, path);
  check_magic(h.magic, "HPMD", h.version, path);
  if (h.n_features != n_features) throw FormatError(path + ": wrong feature count");
  ModelFile m;
  m.kind = h.kind;
  m.n_features = h.n_features;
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

}  // namespace hp
