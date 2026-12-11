"""Model files (HPMD) for the linear model and the trees, read by cpp/include/hp/formats.hpp (load_model).
All integers and floats are little-endian. Change both sides together and bump the version.

<model>.bin  header MODEL_HEADER, then
  kind 0 (linear):  n_features float64 weights, then one float64 bias.  raw = w . x + b
  kind 1 (trees):   (n_trees + 1) uint32 offsets into the node array (tree k is nodes
                    offsets[k] .. offsets[k+1] - 1, root first), then n_nodes NODE_DTYPE records.
                    An internal node goes left if x[feature] <= value, else right. A leaf has
                    feature = -1 and value = its output. raw = sum of the leaves reached.
  The forecast is raw. The two header doubles (cutoff_raw, fire_rate) are always written as 0.
"""
import struct

import numpy as np

FORMAT_VERSION = 1
MODEL_MAGIC = b"HPMD"
MODEL_HEADER = struct.Struct("<4sIIIIIdd")        # magic, version, kind, n_features, n_trees, n_nodes,
                                                  # cutoff_raw, fire_rate
NODE_DTYPE = np.dtype({"names": ["feature", "left", "right", "value"],
                       "formats": ["<i4", "<i4", "<i4", "<f8"],
                       "offsets": [0, 4, 8, 16], "itemsize": 24})
KIND_LINEAR, KIND_TREES = 0, 1


def trees_from_lightgbm(dump):
    """Flatten LightGBM dump_model() output into preorder node arrays with global child indices."""
    nodes, offsets = [], [0]

    def visit(node):
        i = len(nodes)
        nodes.append(None)
        if "leaf_value" in node:
            nodes[i] = (-1, -1, -1, float(node["leaf_value"]))
        else:
            if node["decision_type"] != "<=" or node["missing_type"] != "None":
                raise ValueError(f"unsupported split {node['decision_type']} / {node['missing_type']}")
            left = visit(node["left_child"])
            right = visit(node["right_child"])
            nodes[i] = (int(node["split_feature"]), left, right, float(node["threshold"]))
        return i

    for tree in dump["tree_info"]:
        visit(tree["tree_structure"])
        offsets.append(len(nodes))
    arr = np.zeros(len(nodes), dtype=NODE_DTYPE)
    for j, (feat, left, right, value) in enumerate(nodes):
        arr[j] = (feat, left, right, value)
    return np.array(offsets, dtype="<u4"), arr


def write_model(path, kind, n_features, cutoff_raw, fire_rate, linear=None, trees=None):
    with open(path, "wb") as f:
        if kind == KIND_LINEAR:
            w, b = linear
            f.write(MODEL_HEADER.pack(MODEL_MAGIC, FORMAT_VERSION, kind, n_features, 0, 0, cutoff_raw, fire_rate))
            f.write(np.asarray(w, dtype="<f8").tobytes())
            f.write(np.array([b], dtype="<f8").tobytes())
        else:
            offsets, nodes = trees
            f.write(MODEL_HEADER.pack(MODEL_MAGIC, FORMAT_VERSION, kind, n_features, len(offsets) - 1,
                                      len(nodes), cutoff_raw, fire_rate))
            f.write(offsets.tobytes())
            f.write(nodes.tobytes())
