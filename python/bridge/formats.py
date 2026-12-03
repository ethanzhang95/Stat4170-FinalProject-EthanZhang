"""Binary formats shared by the Python side and the C++ hot path. All integers and floats are
little-endian. cpp/core will mirror these definitions exactly, so change both together and bump
the version.

events.bin   header EVENT_HEADER, then one EVENT_DTYPE record per tape event, in tape order
  kind   0 = quote (p1 bid, p2 ask, s1 bid size, s2 ask size, raw tape units)
         1 = trade (p1 price, s1 size in shares, p2 = s2 = 0)
         2 = inventory update (reserved for the prescribed fill stream, not written yet)
  flags  bit 0 = off-exchange print (DARK), bit 1 = eligible print (CS3 condition filter)
  prices are integer units of $1e-6, times are integer microseconds after midnight

<model>.bin  header MODEL_HEADER, then
  kind 0 (linear):  n_features float64 weights, then one float64 bias.  raw = w . x + b
  kind 1 (trees):   (n_trees + 1) uint32 offsets into the node array (tree k is nodes
                    offsets[k] .. offsets[k+1] - 1, root first), then n_nodes NODE_DTYPE records.
                    An internal node goes left if x[feature] <= value, else right. A leaf has
                    feature = -1 and value = its output. raw = sum of the leaves reached.
  Both kinds: p(next mid move is up) = 1 / (1 + exp(-raw)). The quote shift fires when
  |raw| > cutoff_raw, the cut-off at which it fires on fire_rate of training events.

reference_<name>.bin  header REF_HEADER, then for n rows: has_mid uint8[n], m2 int64[n]
  (bid + ask in $1e-6 units), X float64[n * n_features] row-major, raw float64[n * n_models]
  row-major in the model order given by the manifest. Rows are tape events first_seq .. first_seq + n - 1,
  with features computed from a fresh state at the first row.
"""
import struct

import numpy as np

FORMAT_VERSION = 1

EVENT_MAGIC, MODEL_MAGIC, REF_MAGIC = b"HPEV", b"HPMD", b"HPRF"
EVENT_HEADER = struct.Struct("<4sIQQQ")           # magic, version, count, tape hash (64 bits), reserved
MODEL_HEADER = struct.Struct("<4sIIIIIdd")        # magic, version, kind, n_features, n_trees, n_nodes,
                                                  # cutoff_raw, fire_rate
REF_HEADER = struct.Struct("<4sIQQII")            # magic, version, n_rows, first_seq, n_features, n_models

EVENT_DTYPE = np.dtype({"names": ["seq", "t_us", "p1", "p2", "s1", "s2", "kind", "flags"],
                        "formats": ["<u8", "<i8", "<i8", "<i8", "<i8", "<i8", "u1", "u1"],
                        "offsets": [0, 8, 16, 24, 32, 40, 48, 49], "itemsize": 56})
NODE_DTYPE = np.dtype({"names": ["feature", "left", "right", "value"],
                       "formats": ["<i4", "<i4", "<i4", "<f8"],
                       "offsets": [0, 4, 8, 16], "itemsize": 24})
FLAG_DARK, FLAG_GOOD = 1, 2
KIND_LINEAR, KIND_TREES = 0, 1


# ---------------------------------------------------------------- events
def write_events(path, ev, dark, good, tape_hash_hex):
    n = len(ev["t"])
    rec = np.zeros(n, dtype=EVENT_DTYPE)
    rec["seq"] = np.arange(n, dtype=np.uint64)
    for k in ("t", "p1", "p2", "s1", "s2"):
        rec["t_us" if k == "t" else k] = ev[k]
    rec["kind"] = ev["kind"]
    rec["flags"] = np.where(dark, FLAG_DARK, 0) | np.where(good, FLAG_GOOD, 0)
    with open(path, "wb") as f:
        f.write(EVENT_HEADER.pack(EVENT_MAGIC, FORMAT_VERSION, n, int(tape_hash_hex, 16), 0))
        f.write(rec.tobytes())


def read_events(path):
    with open(path, "rb") as f:
        magic, version, n, tape_hash, _ = EVENT_HEADER.unpack(f.read(EVENT_HEADER.size))
        assert magic == EVENT_MAGIC and version == FORMAT_VERSION, (magic, version)
        rec = np.frombuffer(f.read(), dtype=EVENT_DTYPE)
    assert len(rec) == n
    return rec, f"{tape_hash:016x}"


# ---------------------------------------------------------------- models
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


def read_model(path):
    with open(path, "rb") as f:
        magic, version, kind, n_features, n_trees, n_nodes, cutoff_raw, fire_rate = \
            MODEL_HEADER.unpack(f.read(MODEL_HEADER.size))
        assert magic == MODEL_MAGIC and version == FORMAT_VERSION, (magic, version)
        m = {"kind": kind, "n_features": n_features, "cutoff_raw": cutoff_raw, "fire_rate": fire_rate}
        if kind == KIND_LINEAR:
            m["w"] = np.frombuffer(f.read(8 * n_features), dtype="<f8")
            m["b"] = float(np.frombuffer(f.read(8), dtype="<f8")[0])
        else:
            m["offsets"] = np.frombuffer(f.read(4 * (n_trees + 1)), dtype="<u4")
            m["nodes"] = np.frombuffer(f.read(NODE_DTYPE.itemsize * n_nodes), dtype=NODE_DTYPE)
        assert f.read() == b"", "trailing bytes"
    return m


def model_raw(m, X):
    """Raw score for each row of X, computed only from the file's contents (what C++ will do)."""
    if m["kind"] == KIND_LINEAR:
        return X @ m["w"] + m["b"]
    feat, left, right, value = (m["nodes"][k] for k in ("feature", "left", "right", "value"))
    raw = np.zeros(len(X))
    rows = np.arange(len(X))
    for k in range(len(m["offsets"]) - 1):       # trees summed in order, like LightGBM
        node = np.full(len(X), m["offsets"][k], dtype=np.int64)
        while True:
            internal = feat[node] >= 0
            if not internal.any():
                break
            i = node[internal]
            go_left = X[rows[internal], feat[i]] <= value[i]
            node[internal] = np.where(go_left, left[i], right[i])
        raw += value[node]
    return raw


# ---------------------------------------------------------------- reference outputs
def write_reference(path, first_seq, has_mid, m2, X, raw):
    n, n_features = X.shape
    with open(path, "wb") as f:
        f.write(REF_HEADER.pack(REF_MAGIC, FORMAT_VERSION, n, first_seq, n_features, raw.shape[1]))
        f.write(has_mid.astype("u1").tobytes())
        f.write(m2.astype("<i8").tobytes())
        f.write(np.ascontiguousarray(X, dtype="<f8").tobytes())
        f.write(np.ascontiguousarray(raw, dtype="<f8").tobytes())


def read_reference(path):
    with open(path, "rb") as f:
        magic, version, n, first_seq, n_features, n_models = REF_HEADER.unpack(f.read(REF_HEADER.size))
        assert magic == REF_MAGIC and version == FORMAT_VERSION, (magic, version)
        has_mid = np.frombuffer(f.read(n), dtype="u1").astype(bool)
        m2 = np.frombuffer(f.read(8 * n), dtype="<i8")
        X = np.frombuffer(f.read(8 * n * n_features), dtype="<f8").reshape(n, n_features)
        raw = np.frombuffer(f.read(8 * n * n_models), dtype="<f8").reshape(n, n_models)
        assert f.read() == b"", "trailing bytes"
    return {"first_seq": first_seq, "has_mid": has_mid, "m2": m2, "X": X, "raw": raw}
