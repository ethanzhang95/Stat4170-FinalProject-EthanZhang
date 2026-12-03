"""Verification for the finance notebook. Run from the project directory: .venv/bin/python dev/checks.py

1. The copied CS3 engine reproduces the CS3 full-day result (also with the new shift hook unused).
2. Streaming features match an independent vectorized version, and use no future events.
3. Labels match CS3's mid_at / a direct search, the split purges straddling labels, and the exported
   models (the C++ port's target) reproduce LightGBM and the linear models within 1e-9.
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))   # main.py, fake_broker.py, simulate_as.py

CELLS = ("imports", "parse", "broker", "strategy", "accounting", "latency", "queue",
         "config", "convert", "features", "split", "models", "nn", "quality", "pnl")


def load_engine(*names):
    """Exec the named '# CELL:' chunks of dev/engine.py, in order, into one namespace."""
    src = (HERE / "engine.py").read_text()
    chunks = dict(re.findall(r"# CELL: (\w+)\n(.*?)(?=\n# CELL: |\Z)", src, flags=re.S))
    ns = {}
    for n in names:
        exec(chunks[n], ns)
    return ns


def check_cs3_reproduction(g, tape):
    """CS3 queue-aware baseline at 1 ms, full day, original engine: net -$32.76."""
    res = g["run"](tape, {}, broker_cls=g["QueueBroker"], latency_ms=1.0)
    s = g["summary"](tape, res)
    print(f"  B0 full day, 1 ms, original engine: net {s['net']:.4f}, fills {s['fills']}")
    assert round(s["net"], 2) == -32.76, s["net"]
    assert s["fills"] == 6699, s["fills"]


def check_features_vectorized(g, ev, F):
    """Recompute every feature except vol with array operations, and vol directly on a sample."""
    TICK, cfg, FEAT = g["TICK_PX"], g["CFG"], g["FEATURES"]
    col = {name: j for j, name in enumerate(FEAT)}
    t, k, p1, p2, s1, s2 = (ev[c] for c in ("t", "kind", "p1", "p2", "s1", "s2"))
    n = len(t)
    vq = (k == 0) & (p2 > p1)
    last = np.maximum.accumulate(np.where(vq, np.arange(n), -1))
    has = last >= 0
    assert (has == F["has_mid"]).all()
    li = np.clip(last, 0, None)
    m2 = (p1 + p2)[li]
    assert (m2[has] == F["m2"][has]).all()

    qm = (p1 + p2)[vq]
    keep = np.concatenate([[True], qm[1:] != qm[:-1]])
    assert (t[vq][keep] == F["mid_t"]).all() and (qm[keep] == F["mid_x"]).all()

    ref = {}
    ref["spread"] = (p2 - p1)[li] / TICK
    bs, as_ = s1[li], s2[li]
    ref["imbalance"] = np.where(bs + as_ > 0, (bs - as_) / np.maximum(bs + as_, 1), 0.0)
    for name, W in zip(("ret_100ms", "ret_1s", "ret_10s"), cfg["ret_windows_us"]):
        r = np.searchsorted(F["mid_t"], t - W, side="right") - 1
        ref[name] = np.where(r >= 0, (m2 - F["mid_x"][np.clip(r, 0, None)]) / (2 * TICK), 0.0)

    def window_sum(per_event, W):
        c = np.cumsum(per_event)
        e = np.searchsorted(t, t - W, side="right") - 1
        return c - np.where(e >= 0, c[np.clip(e, 0, None)], 0)

    trade = k == 1
    diff = 2 * p1 - m2
    sign = np.where(~has, 0, np.where(diff > 0, 1, np.where(diff < 0, -1, cfg["trade_sign_tie"])))
    sign = np.where(trade, sign, 0)
    for name, W in zip(("flow_1s", "flow_10s"), cfg["flow_windows_us"]):
        ref[name] = window_sum(sign * s1, W)
    cnt = window_sum(trade.astype(np.int64), cfg["count_window_us"])
    ref["trades_1s"] = cnt
    ref["trade_imb_1s"] = np.where(cnt > 0, window_sum(sign, cfg["count_window_us"]) / np.maximum(cnt, 1), 0.0)

    # OFI between consecutive valid quotes (Cont, Kukanov and Stoikov 2014)
    vb, va_, vbs, vas = p1[vq], p2[vq], s1[vq], s2[vq]
    e = np.zeros(vq.sum(), dtype=np.int64)
    e[1:] = (vbs[1:] * (vb[1:] >= vb[:-1]) - vbs[:-1] * (vb[1:] <= vb[:-1])
             - vas[1:] * (va_[1:] <= va_[:-1]) + vas[:-1] * (va_[1:] >= va_[:-1]))
    C = np.concatenate([[0], np.cumsum(e)])
    q = np.cumsum(vq)                       # valid quotes seen so far
    for name, w in zip(("ofi_1q", "ofi_10q", "ofi_100q"), cfg["ofi_quote_windows"]):
        ref[name] = C[q] - C[np.maximum(q - w, 0)]
    e_ev = np.zeros(n, dtype=np.int64)
    e_ev[vq] = e
    for name, W in zip(("ofi_100ms", "ofi_1s"), cfg["ofi_windows_us"]):
        ref[name] = window_sum(e_ev, W)
    ref["ofi_1s_norm"] = np.where(bs + as_ > 0, ref["ofi_1s"] / np.maximum(bs + as_, 1), 0.0)
    ref["wmid_dev"] = ref["spread"] / 2 * ref["imbalance"]
    change = np.zeros(n, dtype=bool)
    vi = np.flatnonzero(vq)
    change[vi[keep]] = True
    lastc = np.maximum.accumulate(np.where(change, np.arange(n), -1))
    ref["ms_since_move"] = (t - t[np.clip(lastc, 0, None)]) / 1000

    for name, x in ref.items():
        bad = ~np.isclose(x[has], F["X"][has, col[name]], rtol=1e-12, atol=1e-12)
        assert not bad.any(), f"{name}: {bad.sum()} mismatches"

    d = np.diff(F["mid_x"]) / (2 * TICK)
    tc = F["mid_t"][1:]
    hl = cfg["vol_half_life_us"]
    rng = np.random.default_rng(0)
    for i in rng.choice(np.flatnonzero(has), 300, replace=False):
        m = tc <= t[i]
        v = np.sum(d[m] ** 2 * 2.0 ** (-(t[i] - tc[m]) / hl))
        assert np.isclose(np.sqrt(v), F["X"][i, col["vol_30s"]], rtol=1e-9, atol=1e-12)
    print(f"  features: {len(ref)} of {len(FEAT)} match the vectorized version on all {has.sum():,} rows, "
          f"vol matches on 300 sampled rows")


def check_no_lookahead(g, ev, F, cuts):
    """Features computed on a tape truncated at row c equal the full-tape features for rows before c."""
    for c in cuts:
        part = {key: v[:c] for key, v in ev.items()}
        Fc = g["stream_features"](part)
        for key in ("X", "E", "m2"):
            assert np.array_equal(Fc[key], F[key][:c]), key
    print(f"  no look-ahead: truncating at rows {cuts} leaves earlier rows unchanged (X and E)")


def check_labels(g, tape, F):
    """Horizon labels vs CS3's own mid_at (float seconds, dollars), next_move by a direct scan."""
    rng = np.random.default_rng(1)
    for name, spec in g["CFG"]["targets"].items():
        idx = rng.choice(np.flatnonzero(F[f"ok_{name}"]), 2000, replace=False)
        if spec["kind"] == "reg":
            h = spec["horizon_us"] / g["US"]
            ref = (g["mid_at"](tape, tape["t"][idx] + h) - g["mid_at"](tape, tape["t"][idx])) / g["TICK"]
            assert np.allclose(ref, F[f"y_{name}"][idx], atol=1e-6), name
        else:
            t_us = np.round(tape["t"] * 1e6).astype(np.int64)
            for i in idx[:300]:
                later = np.flatnonzero(F["mid_t"] > t_us[i])[0]
                assert F[f"y_{name}"][i] == float(F["mid_x"][later] > F["m2"][i])
    print("  labels: horizon targets match CS3 mid_at on 2,000 rows each, next_move matches a direct scan")


def check_split(g, t, F):
    for name in g["CFG"]["targets"]:
        m = g["split_masks"](t, F, name)
        b1, b2 = m["bounds_us"]
        end = F[f"end_{name}"]
        tr, va, te = m["train"], m["val"], m["test"]
        assert not (tr & va).any() and not (va & te).any() and not (tr & te).any()
        assert end[tr].max() < b1 <= t[va].min() and end[va].max() < b2 <= t[te].min()
        assert end[te].max() < g["CLOSE_US"] and t[tr].min() >= g["OPEN_US"]
    print("  split: blocks disjoint for every target, every label is known inside its own block")


def tree_value(node, x):
    """One LightGBM tree from dump_model(), evaluated the way the C++ port will."""
    while "leaf_value" not in node:
        v = x[node["split_feature"]]
        assert node["decision_type"] == "<="
        if node["missing_type"] == "Zero" and abs(v) <= 1e-35:
            left = node["default_left"]
        else:
            assert node["missing_type"] in ("None", "Zero"), node["missing_type"]
            left = v <= node["threshold"]
        node = node["left_child"] if left else node["right_child"]
    return node["leaf_value"]


def check_exports(g, target, models, linear, key, Xs):
    d = g["CACHE"] / "models"
    worst = 0.0
    for name, m in models.items():
        trees = json.loads((d / f"{target}_{name}_{key}.json").read_text())["tree_info"]
        assert len(trees) == m["k"] == g["CFG"]["sizes"][name]
        raw = m["booster"].predict(Xs, num_iteration=m["k"], raw_score=True)
        mine = np.array([sum(tree_value(tr["tree_structure"], x) for tr in trees) for x in Xs])
        worst = max(worst, np.abs(raw - mine).max())
    assert worst < 1e-9, worst
    r = json.loads((d / f"{target}_linear_{key}.json").read_text())
    z = Xs @ np.array(r["w"]) + r["b"]
    z_eng = Xs @ linear["w"] + linear["b"]
    assert np.abs(z - z_eng).max() < 1e-9
    print(f"  {target}: exported trees reproduce LightGBM raw scores (max diff {worst:.1e}), linear JSON matches")


if __name__ == "__main__":
    t_all = time.time()
    g = load_engine(*CELLS)
    tape = g["load_tape"](g["TAPE_PATH"])
    ev = g["to_events"](tape)
    tape_key = g["file_hash"](g["TAPE_PATH"])
    print(f"tape {tape_key}: {len(ev['t']):,} events")

    print("[1] CS3 reproduction")
    check_cs3_reproduction(g, tape)

    print("[2] features")
    F = g["build_features"](ev, tape_key)
    check_features_vectorized(g, ev, F)
    b1 = g["split_masks"](ev["t"], F, "h1s")["bounds_us"][0]
    check_no_lookahead(g, ev, F, [500_000, int(np.searchsorted(ev["t"], b1))])

    print("[3] labels, split, models")
    check_labels(g, tape, F)
    check_split(g, ev["t"], F)
    if "--models" in sys.argv:
        dk = g["data_key"](tape_key)
        for target, spec in g["CFG"]["targets"].items():
            m = g["split_masks"](ev["t"], F, target)
            y = F[f"y_{target}"]
            key = g["key_of"](dk, target)
            linear = g["fit_linear"](F["X"], y, m, spec["kind"])
            _, models = g["tune_trees"](F["X"], y, m, key, spec["kind"])
            g["export_models"](target, models, linear, key)
            rows = np.random.default_rng(2).choice(np.flatnonzero(m["val"]), 200, replace=False)
            check_exports(g, target, models, linear, key, F["X"][rows])

    print(f"ALL CHECKS PASSED ({time.time() - t_all:.0f}s)")
