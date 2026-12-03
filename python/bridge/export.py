"""Write the files the C++ hot path reads, and check every one by reading it back.

    python/finance/.venv/bin/python python/bridge/export.py

Outputs go to data/bridge/ at the repo root (gitignored: derived from the licensed tape):
  events.bin                 every tape event (formats.py)
  models/{logistic,W1,W2,W3}.bin   next-move models with their shift cut-offs
  reference_open.bin         first 100,000 events: tape start, before the first valid quote
  reference_drop.bin         200,000 events from 10:30, the busiest stretch of the day
  manifest.json              parameters, cut-offs, slice bounds and file hashes
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
FINANCE = REPO / "python" / "finance"
OUT = REPO / "data" / "bridge"
sys.path.insert(0, str(FINANCE / "dev"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.chdir(FINANCE)                                   # the engine's tape and cache paths are relative to here

import formats as fm                                # noqa: E402
from checks import CELLS, load_engine               # noqa: E402

TARGET = "next_move"
MODEL_ORDER = ["logistic", "W1", "W2", "W3"]
FIRE_RATE = 0.30
N_CUTOFF_ROWS = 200_000
SLICES = {"open": (0, 100_000), "drop": ("10:30", 200_000)}
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    g = load_engine(*CELLS)
    CFG = g["CFG"]
    (OUT / "models").mkdir(parents=True, exist_ok=True)

    tape = g["load_tape"](g["TAPE_PATH"])
    ev = g["to_events"](tape)
    t = ev["t"]
    tape_key = g["file_hash"](g["TAPE_PATH"])
    F = g["build_features"](ev, tape_key)
    m = g["split_masks"](t, F, TARGET)
    y = F[f"y_{TARGET}"]
    key = g["key_of"](g["data_key"](tape_key), TARGET)
    log(f"tape {tape_key}, {len(t):,} events")

    # ------------------------------------------------------------ models
    linear = g["fit_linear"](F["X"], y, m, "clf")
    _, trees = g["tune_trees"](F["X"], y, m, key, "clf")
    log(f"models loaded: logistic C={linear['param']}, "
        + ", ".join(f"{n} lr={trees[n]['learning_rate']} min_leaf={trees[n]['min_data_in_leaf']}" for n in MODEL_ORDER[1:]))

    def raw_of(name, X):
        if name == "logistic":
            return X @ linear["w"] + linear["b"]
        tm = trees[name]
        return tm["booster"].predict(X, num_iteration=tm["k"], raw_score=True)

    rng = np.random.default_rng(CFG["seed"])
    cut_rows = rng.choice(np.flatnonzero(m["train"]), N_CUTOFF_ROWS, replace=False)
    val_rows = np.random.default_rng(CFG["seed"] + 1).choice(np.flatnonzero(m["val"]), 2_000, replace=False)
    manifest_models = {}
    for name in MODEL_ORDER:
        raw_train = raw_of(name, F["X"][cut_rows])
        cutoff = float(np.quantile(np.abs(raw_train), 1 - FIRE_RATE))
        path = OUT / "models" / f"{name}.bin"
        if name == "logistic":
            fm.write_model(path, fm.KIND_LINEAR, len(g["FEATURES"]), cutoff, FIRE_RATE, linear=(linear["w"], linear["b"]))
            info = {"C": linear["param"]}
        else:
            tm = trees[name]
            offsets, nodes = fm.trees_from_lightgbm(tm["booster"].dump_model(num_iteration=tm["k"]))
            fm.write_model(path, fm.KIND_TREES, len(g["FEATURES"]), cutoff, FIRE_RATE, trees=(offsets, nodes))
            info = {"trees": tm["k"], "learning_rate": tm["learning_rate"], "min_data_in_leaf": tm["min_data_in_leaf"],
                    "nodes": int(len(nodes)), "bytes_as_written": int(nodes.nbytes)}
        # read back and check against the library on training and validation rows
        mf = fm.read_model(path)
        assert mf["cutoff_raw"] == cutoff and mf["fire_rate"] == FIRE_RATE
        worst = 0.0
        for rows in (cut_rows[:2_000], val_rows):
            worst = max(worst, float(np.abs(fm.model_raw(mf, F["X"][rows]) - raw_of(name, F["X"][rows])).max()))
        assert worst < 1e-12, (name, worst)
        fired = float(np.mean(np.abs(raw_train) > cutoff))
        assert abs(fired - FIRE_RATE) < 1e-4, fired
        manifest_models[name] = {**info, "cutoff_raw": cutoff, "fire_rate": FIRE_RATE, "max_abs_diff_vs_library": worst,
                                 "sha256": sha(path)}
        log(f"{name}: cut-off |raw| > {cutoff:.6f} fires on {fired:.4f} of training rows, "
            f"file vs library max diff {worst:.1e}")

    # ------------------------------------------------------------ events
    path = OUT / "events.bin"
    fm.write_events(path, ev, tape["dark"], tape["good"], tape_key)
    rec, h = fm.read_events(path)
    assert h == tape_key and len(rec) == len(t)
    assert (rec["seq"] == np.arange(len(t))).all() and (rec["t_us"] == t).all() and (rec["kind"] == ev["kind"]).all()
    for k in ("p1", "p2", "s1", "s2"):
        assert (rec[k] == ev[k]).all(), k
    assert ((rec["flags"] & fm.FLAG_DARK > 0) == tape["dark"]).all()
    assert ((rec["flags"] & fm.FLAG_GOOD > 0) == tape["good"]).all()
    log(f"events.bin: {len(rec):,} records, {path.stat().st_size / 1e6:.1f} MB, read back exactly")

    # ------------------------------------------------------------ reference slices
    manifest_slices = {}
    for name, (start, n) in SLICES.items():
        if isinstance(start, str):
            hh, mm = map(int, start.split(":"))
            start = int(np.searchsorted(t, (hh * 3600 + mm * 60) * 1_000_000))
        end = start + n
        S = g["stream_features"]({k: v[start:end] for k, v in ev.items()})
        raw = np.column_stack([raw_of(mn, S["X"]) for mn in MODEL_ORDER])
        path = OUT / f"reference_{name}.bin"
        fm.write_reference(path, start, S["has_mid"], S["m2"], S["X"], raw)
        R = fm.read_reference(path)
        assert R["first_seq"] == start and (R["has_mid"] == S["has_mid"]).all() and (R["m2"] == S["m2"]).all()
        assert np.array_equal(R["X"], S["X"]) and np.array_equal(R["raw"], raw)
        hm = S["has_mid"]
        for j, mn in enumerate(MODEL_ORDER):
            d = np.abs(fm.model_raw(fm.read_model(OUT / "models" / f"{mn}.bin"), S["X"][hm]) - raw[hm, j]).max()
            assert d < 1e-12, (name, mn, d)
        manifest_slices[name] = {"first_seq": start, "rows": n, "rows_with_mid": int(hm.sum()),
                                 "t_first_us": int(t[start]), "t_last_us": int(t[end - 1]), "sha256": sha(path)}
        log(f"reference_{name}.bin: events {start:,}-{end - 1:,} "
            f"({t[start] / 3.6e9:.4f}h-{t[end - 1] / 3.6e9:.4f}h), {hm.sum():,} rows with a mid, read back exactly")

    manifest = {"format_version": fm.FORMAT_VERSION, "tape_hash": tape_key, "data_key": g["data_key"](tape_key),
                "target": TARGET, "features": g["FEATURES"], "model_order": MODEL_ORDER, "models": manifest_models,
                "slices": manifest_slices, "events_sha256": sha(OUT / "events.bin"),
                "feature_settings": {k: CFG[k] for k in g["FEATURE_KEYS"] if k not in ("targets", "split")}}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    log(f"all files written to {OUT} and checked")


if __name__ == "__main__":
    main()
