// Model evaluators (design doc 1.6).
//
//   LinearModel   logistic regression: raw = w . x + b
//   PointerTrees  S0 to S2 baseline: one heap node per tree node, children by pointer
//   FlatTrees     S3: all nodes in one contiguous array of 16-byte nodes, left child = next node
//
// Both tree layouts walk the trees with the same loop shape, so S3 measures memory layout and not
// a different code shape. Trees are summed in file order, like LightGBM. The model output is a raw
// score; p(next move up) = 1 / (1 + exp(-raw)), and the one-tick shift fires when |raw| > cutoff.
#pragma once
#include <cmath>
#include <concepts>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#endif

#include "hp/constants.hpp"
#include "hp/formats.hpp"

namespace hp {

// N is the number of features: 18 for the CS3 tape, MboFeatures::kNumAll for MBO (plan v10).
template <int N>
using FeatureRowN = std::span<const double, N>;
using FeatureRow = FeatureRowN<kNumFeatures>;

template <class M>
concept Model = requires(const M& m, FeatureRow x) {
  { m.raw(x) } noexcept -> std::same_as<double>;
  { m.cutoff_raw() } noexcept -> std::same_as<double>;
};

// W0: inventory skew only. Deliberately not a Model, so the hot path drops features and inference
// at compile time.
struct NoModel {};

// +1 / -1 ticks when the model is confident enough, else 0.
inline std::int8_t shift_of(double raw, double cutoff) noexcept {
  return std::abs(raw) > cutoff ? (raw > 0 ? 1 : -1) : 0;
}

// ------------------------------------------------------------------ linear (logistic or ridge)
template <int N>
class LinearModelT {
 public:
  explicit LinearModelT(const ModelFile& f) : b_(f.b), cutoff_(f.cutoff_raw) {
    if (f.kind != 0) throw FormatError("not a linear model file");
    if (f.w.size() != N) throw FormatError("linear model has the wrong feature count");
    for (int j = 0; j < N; ++j) w_[j] = f.w[j];
  }
  double raw(FeatureRowN<N> x) const noexcept {
    double s = 0.0;
    for (int j = 0; j < N; ++j) s += w_[j] * x[j];
    return s + b_;
  }
  double cutoff_raw() const noexcept { return cutoff_; }

 private:
  double w_[N];
  double b_, cutoff_;
};
using LinearModel = LinearModelT<kNumFeatures>;

// ------------------------------------------------------------------ S0 to S2: pointer trees
template <int N>
class PointerTreesT {
 public:
  struct PNode {
    std::int32_t feature;                 // -1 for a leaf
    double value;                         // split threshold, or leaf output
    std::unique_ptr<PNode> left, right;
  };

  explicit PointerTreesT(const ModelFile& f) : cutoff_(f.cutoff_raw) {
    if (f.kind != 1) throw FormatError("not a tree model file");
    roots_.reserve(f.offsets.size() - 1);
    for (std::size_t k = 0; k + 1 < f.offsets.size(); ++k) roots_.push_back(build(f.nodes, f.offsets[k]));
  }

  double raw(FeatureRowN<N> x) const noexcept {
    double raw = 0.0;
    for (const auto& root : roots_) {
      const PNode* n = root.get();
      while (n->feature >= 0) n = x[n->feature] <= n->value ? n->left.get() : n->right.get();
      raw += n->value;
    }
    return raw;
  }
  double cutoff_raw() const noexcept { return cutoff_; }

  // Share of child nodes that sit exactly one allocation after their parent in memory. Near 1 means
  // the allocator laid the trees out almost contiguously anyway, which would shrink the S3 effect.
  double adjacency_ratio() const {
    std::size_t adjacent = 0, children = 0;
    std::ptrdiff_t stride = 0;
    for (const auto& root : roots_) count_adjacent(root.get(), adjacent, children, stride);
    return children ? static_cast<double>(adjacent) / static_cast<double>(children) : 0.0;
  }
  std::size_t n_trees() const { return roots_.size(); }

 private:
  static std::unique_ptr<PNode> build(const std::vector<NodeRec>& nodes, std::uint32_t i) {
    const NodeRec& r = nodes.at(i);
    auto n = std::make_unique<PNode>();
    n->feature = r.feature;
    n->value = r.value;
    if (r.feature >= 0) {                 // preorder: build the parent, then its left subtree, then its right
      n->left = build(nodes, static_cast<std::uint32_t>(r.left));
      n->right = build(nodes, static_cast<std::uint32_t>(r.right));
    }
    return n;
  }
  static void count_adjacent(const PNode* n, std::size_t& adjacent, std::size_t& children, std::ptrdiff_t& stride) {
    if (n->feature < 0) return;
    const auto* p = reinterpret_cast<const char*>(n);
    for (const PNode* c : {n->left.get(), n->right.get()}) {
      const std::ptrdiff_t d = reinterpret_cast<const char*>(c) - p;
      if (stride == 0 && d > 0) stride = d;   // the allocator's step for a PNode, taken from the first child
      adjacent += (d == stride);
      ++children;
    }
    count_adjacent(n->left.get(), adjacent, children, stride);
    count_adjacent(n->right.get(), adjacent, children, stride);
  }

  std::vector<std::unique_ptr<PNode>> roots_;
  double cutoff_;
};
using PointerTrees = PointerTreesT<kNumFeatures>;

// ------------------------------------------------------------------ S3: flat trees
// Memory for the flat node array. With huge = true on Linux, the block is 2 MB aligned and marked
// for transparent hugepages with madvise (needs THP mode "madvise" or "always"). The design does
// not use MAP_HUGETLB, which needs pre-reserved hugepages.
struct ModelMemory {
  void* p = nullptr;
  std::size_t bytes = 0;
  bool huge_requested = false;
  ModelMemory() = default;
  ModelMemory(std::size_t n, bool huge) : bytes(n), huge_requested(huge) {
    const std::size_t align = huge ? (std::size_t{2} << 20) : 64;
    const std::size_t rounded = (n + align - 1) / align * align;
    p = std::aligned_alloc(align, rounded ? rounded : align);
    if (!p) throw FormatError("model memory allocation failed");
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (huge) ::madvise(p, rounded, MADV_HUGEPAGE);
#endif
  }
  ModelMemory(const ModelMemory&) = delete;
  ModelMemory& operator=(const ModelMemory&) = delete;
  ModelMemory(ModelMemory&& o) noexcept : p(o.p), bytes(o.bytes), huge_requested(o.huge_requested) { o.p = nullptr; }
  ~ModelMemory() { std::free(p); }
};

template <int N>
class FlatTreesT {
 public:
  struct FlatNode {
    std::int32_t feature;                 // -1 for a leaf
    std::int32_t right;                   // index of the right child (the left child is the next node)
    double value;                         // split threshold, or leaf output
  };
  static_assert(sizeof(FlatNode) == 16);

  explicit FlatTreesT(const ModelFile& f, bool hugepages = false)
      : mem_(sizeof(FlatNode) * f.nodes.size(), hugepages), cutoff_(f.cutoff_raw) {
    if (f.kind != 1) throw FormatError("not a tree model file");
    nodes_ = static_cast<FlatNode*>(mem_.p);
    n_nodes_ = f.nodes.size();
    for (std::size_t i = 0; i < f.nodes.size(); ++i) {
      const NodeRec& r = f.nodes[i];
      if (r.feature >= 0 && r.left != static_cast<std::int32_t>(i + 1))
        throw FormatError("tree file is not in preorder: left child is not the next node");
      nodes_[i] = FlatNode{r.feature, r.feature >= 0 ? r.right : -1, r.value};
    }
    roots_.assign(f.offsets.begin(), f.offsets.end() - 1);
  }

  double raw(FeatureRowN<N> x) const noexcept {
    double raw = 0.0;
    const FlatNode* nodes = nodes_;
    for (std::uint32_t root : roots_) {
      std::uint32_t i = root;
      while (nodes[i].feature >= 0)
        i = x[nodes[i].feature] <= nodes[i].value ? i + 1 : static_cast<std::uint32_t>(nodes[i].right);
      raw += nodes[i].value;
    }
    return raw;
  }
  double cutoff_raw() const noexcept { return cutoff_; }
  std::size_t bytes() const { return sizeof(FlatNode) * n_nodes_; }
  std::size_t n_trees() const { return roots_.size(); }

 private:
  ModelMemory mem_;
  FlatNode* nodes_ = nullptr;
  std::size_t n_nodes_ = 0;
  std::vector<std::uint32_t> roots_;
  double cutoff_;
};
using FlatTrees = FlatTreesT<kNumFeatures>;

static_assert(Model<LinearModel> && Model<PointerTrees> && Model<FlatTrees> && !Model<NoModel>);

}  // namespace hp
