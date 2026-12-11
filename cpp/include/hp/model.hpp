// Model evaluators for the linear model and the trees. raw(x) is the forecast.
//
//   LinearModelT   ridge regression: raw = w . x + b
//   PointerTreesT  the textbook layout: one heap node per tree node, children by pointer (a comparison)
//   FlatTreesT     the plain layout: all nodes in one array of 16-byte nodes, left child = next node
//   FastTreesT     the fast layout: 8-byte nodes, G trees walked in lockstep, same answer bit for bit
//
// Pointer and flat trees walk the trees with the same loop shape, so they differ only in memory
// layout. Trees are summed in file order, like LightGBM.
#pragma once
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#endif

#include "hp/formats.hpp"

namespace hp {

// N is the number of features (MboFeatures::kNumAll).
template <int N>
using FeatureRowN = std::span<const double, N>;

// ------------------------------------------------------------------ linear
template <int N>
class LinearModelT {
 public:
  explicit LinearModelT(const ModelFile& f) : b_(f.b) {
    if (f.kind != 0) throw FormatError("not a linear model file");
    if (f.w.size() != N) throw FormatError("linear model has the wrong feature count");
    for (int j = 0; j < N; ++j) w_[j] = f.w[j];
  }
  double raw(FeatureRowN<N> x) const noexcept {
    double s = 0.0;
    for (int j = 0; j < N; ++j) s += w_[j] * x[j];
    return s + b_;
  }

 private:
  double w_[N];
  double b_;
};

// ------------------------------------------------------------------ pointer trees
template <int N>
class PointerTreesT {
 public:
  struct PNode {
    std::int32_t feature;                 // -1 for a leaf
    double value;                         // split threshold, or leaf output
    std::unique_ptr<PNode> left, right;
  };

  explicit PointerTreesT(const ModelFile& f) {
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

  std::vector<std::unique_ptr<PNode>> roots_;
};

// ------------------------------------------------------------------ flat trees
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
  ModelMemory& operator=(ModelMemory&& o) noexcept {
    if (this != &o) {
      std::free(p);
      p = std::exchange(o.p, nullptr);
      bytes = o.bytes;
      huge_requested = o.huge_requested;
    }
    return *this;
  }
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
      : mem_(sizeof(FlatNode) * f.nodes.size(), hugepages) {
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

 private:
  ModelMemory mem_;
  FlatNode* nodes_ = nullptr;
  std::size_t n_nodes_ = 0;
  std::vector<std::uint32_t> roots_;
};

// ------------------------------------------------------------------ fast trees
// Same trees and same answer as FlatTrees, bit for bit, built for a 2 MB L2 (c7i, Sapphire Rapids):
//   * 8-byte nodes {float threshold, u8 feature, u16 right offset}: 8 per cache line, ~1 MB for 512 trees.
//     The left child is the next node (preorder). Leaf values live in a separate double array.
//   * Exact with float thresholds because the inputs are float-rounded (the replay rounds every feature
//     to float32 as in training). For a float x and a double t, x <= t exactly when x <= fdown(t), the
//     largest float not above t. Inputs that are not float-rounded can take a different branch.
//   * G trees are walked in lockstep so G memory loads are in flight at once. Trees are grouped by
//     depth, and each group runs a fixed number of steps (its deepest leaf) with no exit branch: a
//     leaf points at itself (right offset 0) and reads feature N, which is NaN, so "x <= t" is false.
//   * Each tree's leaf goes into a slot by its file position, and the slots are summed in file order,
//     the same additions in the same order as FlatTrees.
template <int N, int G>
class FastTreesT {
 public:
  struct Node {
    float thr;              // fdown(split threshold); for a leaf, the bits of its index into leaves_
    std::uint8_t feat;      // split feature; N for a leaf
    std::uint8_t pad;
    std::uint16_t right;    // right child = this node + right; 0 for a leaf (stays put)
  };
  static_assert(sizeof(Node) == 8);
  static_assert(N < 255 && G >= 1);
  static constexpr int kXPad = (N + 1 + 15) / 16 * 16;   // N features, then NaN

  explicit FastTreesT(const ModelFile& f, bool hugepages = false) {
    if (f.kind != 1) throw FormatError("not a tree model file");
    const std::size_t T = f.offsets.size() - 1;
    n_trees_ = T;
    std::vector<int> depth(T);
    std::size_t n_leaves = 0;
    for (std::size_t k = 0; k < T; ++k) depth[k] = tree_depth(f, k, n_leaves);
    std::vector<std::uint32_t> order(T);
    for (std::uint32_t k = 0; k < T; ++k) order[k] = k;
    std::stable_sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) { return depth[a] < depth[b]; });

    // one block: nodes (plus one spare leaf for padding a short last group), then leaf values
    const std::size_t n_nodes = f.nodes.size() + 1;
    const std::size_t node_bytes = (sizeof(Node) * n_nodes + 63) / 64 * 64;
    mem_ = ModelMemory(node_bytes + sizeof(double) * (n_leaves + 1), hugepages);
    nodes_ = static_cast<Node*>(mem_.p);
    leaves_ = reinterpret_cast<double*>(static_cast<char*>(mem_.p) + node_bytes);

    std::uint32_t at = 0, leaf = 0;
    std::vector<std::uint32_t> root(T);
    for (std::uint32_t k : order) {
      root[k] = at;
      for (std::uint32_t i = f.offsets[k]; i < f.offsets[k + 1]; ++i, ++at) {
        const NodeRec& r = f.nodes[i];
        if (r.feature < 0) {
          leaves_[leaf] = r.value;
          nodes_[at] = Node{std::bit_cast<float>(leaf++), static_cast<std::uint8_t>(N), 0, 0};
          continue;
        }
        if (r.feature >= N) throw FormatError("tree split on a feature past N");
        if (r.left != static_cast<std::int32_t>(i + 1)) throw FormatError("tree file is not in preorder");
        const std::int64_t off = static_cast<std::int64_t>(r.right) - static_cast<std::int64_t>(i);
        if (off <= 1 || off > 0xFFFF) throw FormatError("right child too far for a 16-bit offset");
        nodes_[at] = Node{fdown(r.value), static_cast<std::uint8_t>(r.feature), 0, static_cast<std::uint16_t>(off)};
      }
    }
    const std::uint32_t spare = at;   // a leaf with value 0, written to slot T, which is never summed
    leaves_[leaf] = 0.0;
    nodes_[spare] = Node{std::bit_cast<float>(leaf), static_cast<std::uint8_t>(N), 0, 0};

    const std::size_t n_groups = (T + G - 1) / G;
    start_.assign(n_groups * G, spare);
    slot_.assign(n_groups * G, static_cast<std::uint32_t>(T));
    steps_.assign(n_groups, 0);
    for (std::size_t j = 0; j < T; ++j) {
      start_[j] = root[order[j]];
      slot_[j] = order[j];
      steps_[j / G] = std::max(steps_[j / G], depth[order[j]]);
    }
    leafval_.assign(T + 1, 0.0);
  }

  double raw(FeatureRowN<N> x) const noexcept {
    alignas(64) float xf[kXPad];
    for (int i = 0; i < N; ++i) xf[i] = static_cast<float>(x[i]);
    for (int i = N; i < kXPad; ++i) xf[i] = std::numeric_limits<float>::quiet_NaN();
    const Node* nodes = nodes_;
    double* out = leafval_.data();
    const std::size_t n_groups = steps_.size();
    for (std::size_t g = 0; g < n_groups; ++g) {
      std::uint32_t idx[G];
      for (int k = 0; k < G; ++k) idx[k] = start_[g * G + k];
      for (int s = steps_[g]; s > 0; --s) {
        for (int k = 0; k < G; ++k) {
          const Node n = nodes[idx[k]];
          const std::uint32_t m = 0u - static_cast<std::uint32_t>(xf[n.feat] <= n.thr);   // all ones = go left
          idx[k] += (1u & m) | (static_cast<std::uint32_t>(n.right) & ~m);
        }
      }
      for (int k = 0; k < G; ++k) out[slot_[g * G + k]] = leaves_[std::bit_cast<std::uint32_t>(nodes[idx[k]].thr)];
    }
    double raw = 0.0;
    for (std::size_t t = 0; t < n_trees_; ++t) raw += out[t];
    return raw;
  }

  // the largest float not above t
  static float fdown(double t) noexcept {
    float v = static_cast<float>(t);
    if (static_cast<double>(v) > t) v = std::nextafter(v, -std::numeric_limits<float>::infinity());
    return v;
  }

 private:
  // depth of the deepest leaf (a lone leaf is 0), and count the leaves
  static int tree_depth(const ModelFile& f, std::size_t k, std::size_t& n_leaves) {
    int best = 0;
    std::vector<std::pair<std::uint32_t, int>> stack{{f.offsets[k], 0}};
    while (!stack.empty()) {
      const auto [i, d] = stack.back();
      stack.pop_back();
      const NodeRec& r = f.nodes.at(i);
      if (r.feature < 0) { ++n_leaves; best = std::max(best, d); continue; }
      stack.push_back({static_cast<std::uint32_t>(r.left), d + 1});
      stack.push_back({static_cast<std::uint32_t>(r.right), d + 1});
    }
    return best;
  }

  ModelMemory mem_;
  Node* nodes_ = nullptr;
  double* leaves_ = nullptr;
  std::size_t n_trees_ = 0;
  std::vector<std::uint32_t> start_, slot_;   // per group position: root node, file position of the tree
  std::vector<int> steps_;                    // per group: steps to reach its deepest leaf
  mutable std::vector<double> leafval_;       // scratch: one value per tree, so one object per thread
};

}  // namespace hp
