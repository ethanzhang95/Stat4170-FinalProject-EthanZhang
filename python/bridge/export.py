"""Write the files the C++ hot path reads, and check every one by reading it back.

    python/finance/.venv/bin/python python/bridge/export.py

Outputs go to data/bridge/ at the repo root (gitignored: derived from the licensed tape):
  events.bin                 every tape event (formats.py)
  models/{logistic,W1,W2,W3}.bin   next-move models with their shift cut-offs
  reference_open.bin         first 100,000 events: tape start, before the first valid quote
  reference_drop.bin         200,000 events from 10:30, the busiest stretch of the day
  stream.bin                 tape events plus B0's prescribed fills (kind 2), the C++ input stream
  sample.bin                 every 100th full-day event with a mid: features and raw scores
  decisions_{full,open,drop}_{W0,W1}.bin   quote_tick's decision after every stream message
  manifest.json              parameters, cut-offs, slice bounds, ring sizes, strategy constants, hashes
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
import prescribed as pr                             # noqa: E402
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

    # ------------------------------------------------------------ the time gate means the same thing in both units
    for edge_s, edge_us in ((g["OPEN_S"], g["OPEN_US"]), (g["CLOSE_S"], g["CLOSE_US"])):
        assert ((tape["t"] >= edge_s) == (t >= edge_us)).all(), "float-second and integer-us session gates differ"

    # ------------------------------------------------------------ prescribed fills and the merged stream
    b0 = g["run"](tape, {}, broker_cls=g["QueueBroker"], latency_ms=1.0)
    fills = b0["fills"]
    fills_full, fseq, fpx, fsigned = pr.fills_by_trade(tape, fills)
    events_rec, _ = fm.read_events(OUT / "events.bin")
    stream = fm.merge_fills(events_rec, fseq, fpx, fsigned)
    fm.write_stream(OUT / "stream.bin", stream, tape_key)
    srec, h = fm.read_stream(OUT / "stream.bin")
    tape_part = srec[srec["kind"] != fm.KIND_FILL]
    assert h == tape_key and len(srec) == len(t) + len(fills) and np.array_equal(tape_part, events_rec)
    log(f"stream.bin: {len(t):,} tape events + {len(fills):,} prescribed fills (B0 full day, 1 ms)")

    def stream_index(i):              # stream position of tape event i
        return int(i + np.searchsorted(fseq, i, side="left"))

    # ------------------------------------------------------------ reference decisions from the real quote_tick
    F_raw_w1 = raw_of("W1", F["X"])
    manifest_dec = {}

    def save_dec(tag, i0, i1, model, shift, has_mid):
        fa = fills_full if (i0, i1) == (0, len(t)) else pr.fills_by_trade(tape, fills, i0, i1)[0]
        dec = pr.reference_decisions(g, tape, i0, i1, fa, shift, has_mid)
        path = OUT / f"decisions_{tag}_{model}.bin"
        fm.write_decisions(path, stream_index(i0), pr.MODEL_IDS[model], dec)
        back = fm.read_decisions(path)
        assert np.array_equal(back["dec"], dec)
        manifest_dec[f"{tag}_{model}"] = {"first_stream_index": stream_index(i0), "n": len(dec), "first_seq": i0,
                                           "inventory_range": [int(dec["inv"].min()), int(dec["inv"].max())],
                                           "sent": int(((dec["flags"] & (fm.DEC_BID_SENT | fm.DEC_ASK_SENT)) > 0).sum()),
                                           "sha256": sha(path)}
        log(f"decisions_{tag}_{model}.bin: {len(dec):,} messages, inventory {dec['inv'].min()}..{dec['inv'].max()}")

    cut_w1 = manifest_models["W1"]["cutoff_raw"]
    save_dec("full", 0, len(t), "W0", None, None)
    save_dec("full", 0, len(t), "W1", pr.shift_ticks_from(F_raw_w1, F["has_mid"], cut_w1), F["has_mid"])
    for name, info in manifest_slices.items():
        R = fm.read_reference(OUT / f"reference_{name}.bin")
        i0, i1 = info["first_seq"], info["first_seq"] + info["rows"]
        save_dec(name, i0, i1, "W0", None, None)
        w1 = MODEL_ORDER.index("W1")
        save_dec(name, i0, i1, "W1", pr.shift_ticks_from(R["raw"][:, w1], R["has_mid"], cut_w1), R["has_mid"])

    # ------------------------------------------------------------ full-day feature sample
    rows = np.flatnonzero(F["has_mid"])[::fm.SAMPLE_STEP]
    sraw = np.column_stack([raw_of(mn, F["X"][rows]) for mn in MODEL_ORDER])
    fm.write_sample(OUT / "sample.bin", rows, F["X"][rows], sraw)
    S2 = fm.read_sample(OUT / "sample.bin")
    assert np.array_equal(S2["X"], F["X"][rows]) and np.array_equal(S2["raw"], sraw)
    fire_counts = {mn: int((np.abs(sraw[:, j]) > manifest_models[mn]["cutoff_raw"]).sum())
                   for j, mn in enumerate(MODEL_ORDER)}
    log(f"sample.bin: {len(rows):,} rows, shift fires on {fire_counts}")

    # ------------------------------------------------------------ ring sizes the C++ feature state needs
    def max_in_window(times, W):
        j = np.searchsorted(times, times - W, side="right")
        return int((np.arange(len(times)) - j + 1).max()) if len(times) else 0
    trade_t = t[ev["kind"] == 1]
    ring_max = {"mid_changes_10s": max_in_window(F["mid_t"], 10_000_000),
                "trades_10s": max_in_window(trade_t, 10_000_000),
                "valid_quotes_1s": max_in_window(t[(ev["kind"] == 0) & (ev["p2"] > ev["p1"])], 1_000_000)}

    manifest = {"format_version": fm.FORMAT_VERSION, "tape_hash": tape_key, "data_key": g["data_key"](tape_key),
                "target": TARGET, "features": g["FEATURES"], "model_order": MODEL_ORDER, "models": manifest_models,
                "model_ids": pr.MODEL_IDS,
                "slices": manifest_slices, "events_sha256": sha(OUT / "events.bin"),
                "stream": {"n": len(srec), "n_fills": len(fills), "source": "B0 full day, queue fills, 1 ms latency",
                           "sha256": sha(OUT / "stream.bin")},
                "decisions": manifest_dec,
                "sample": {"step": fm.SAMPLE_STEP, "rows": len(rows), "fire_counts": fire_counts,
                           "sha256": sha(OUT / "sample.bin")},
                "ring_max": ring_max,
                "strategy": {"tick_px": g["TICK_PX"], "offset_px": int(round(g["QUOTE_OFFSET"] * 1e6)),
                             "skew_px_per_share": int(round(g["INVENTORY_SKEW"] * 1e6)),
                             "max_inventory": g["MAX_INVENTORY"], "order_size": g["ORDER_SIZE"],
                             "open_us": g["OPEN_US"], "close_us": g["CLOSE_US"]},
                "feature_settings": {k: CFG[k] for k in g["FEATURE_KEYS"] if k not in ("targets", "split")}}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    log(f"all files written to {OUT} and checked")


if __name__ == "__main__":
    main()
