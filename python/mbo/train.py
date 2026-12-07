"""Fit and tune the linear, weighted-mid and tree models for every horizon (plan v10, Sections 3.3, 3.4).

Stage "valid": fit on the training days, choose settings on the validation days, and save models
fitted on the training days (used to pick the fast and smart models on validation).
Stage "final": refit the chosen settings on training + validation days (used on the test days).

Every model predicts the mid move in ticks. Settings are chosen by validation R^2 against the zero
forecast (CS3's driftless baseline). Models and a results table go to data/models/<stage>/.

Run from Stat4170-FinalProject:
  python/finance/.venv/bin/python python/mbo/train.py valid
  python/finance/.venv/bin/python python/mbo/train.py final
"""
import itertools
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from dataset import HORIZONS_NS, TRAIN, VALID, Day  # noqa: E402

SEED = 4170
OUT = Path("data/models")
TUNE_ROWS = 2_000_000          # rows sampled from the training days to tune trees on
RIDGE_ALPHAS = [0.1, 10.0, 1000.0]
TREES = {   # fixed tree counts (plan 3.3), tuned leaves, learning rate and minimum leaf size
    "trees_small": dict(n_estimators=32, grid=dict(num_leaves=[15, 31, 63], learning_rate=[0.1, 0.2],
                                                   min_child_samples=[200, 2000])),
    "trees_big": dict(n_estimators=512, grid=dict(num_leaves=[31, 63, 127], learning_rate=[0.02, 0.05],
                                                  min_child_samples=[200, 2000])),
}


def load(days, max_rows=None, seed=SEED):
    """Features and targets for every horizon, optionally a fixed random sample of rows."""
    days = [Day(d) for d in days]
    n = sum(len(d.rg) for d in days)
    keep = None
    if max_rows and max_rows < n:
        keep = np.zeros(n, bool)
        keep[np.random.default_rng(seed).choice(n, max_rows, replace=False)] = True
    X, Y, OK, start = [], {h: [] for h in HORIZONS_NS}, {h: [] for h in HORIZONS_NS}, 0
    for d in days:
        idx = np.arange(len(d.rg)) if keep is None else np.flatnonzero(keep[start:start + len(d.rg)])
        start += len(d.rg)
        X.append(np.asarray(d.X[idx]))
        for h, ns in HORIZONS_NS.items():
            y, ok = d.target(ns, idx)
            Y[h].append(y)
            OK[h].append(ok)
    return days[0].names, np.concatenate(X), {h: np.concatenate(v) for h, v in Y.items()}, \
        {h: np.concatenate(v) for h, v in OK.items()}


def r2(y, p):
    return float(1 - np.sum((y - p) ** 2) / np.sum(y ** 2))


def fit_ridge(X, y, alpha):
    """Ridge on standardized features, returned in raw-feature units: p = X @ w + b."""
    mu, sd = X.mean(0, dtype=np.float64), X.std(0, dtype=np.float64) + 1e-12
    Z = (X - mu) / sd
    A = Z.T @ Z + alpha * np.eye(Z.shape[1])
    v = np.linalg.solve(A, Z.T @ (y - y.mean()))
    w = v / sd
    return w, float(y.mean() - mu @ w)


def main(stage):
    t0 = time.time()
    out = OUT / stage
    out.mkdir(parents=True, exist_ok=True)
    names, Xtr, Ytr, OKtr = load(TRAIN)
    _, Xva, Yva, OKva = load(VALID)
    wmid = names.index("wmid_dev")
    print(f"loaded {len(Xtr):,} train and {len(Xva):,} validation rows in {time.time() - t0:.0f}s", flush=True)
    sub = np.random.default_rng(SEED).choice(len(Xtr), min(TUNE_ROWS, len(Xtr)), replace=False)
    chosen_path = OUT / "valid" / "results.json"
    chosen = json.loads(chosen_path.read_text()) if stage == "final" else {}
    if stage == "final":                                   # refit on train + validation
        Xtr = np.concatenate([Xtr, Xva])
        for h in HORIZONS_NS:
            Ytr[h] = np.concatenate([Ytr[h], Yva[h]])
            OKtr[h] = np.concatenate([OKtr[h], OKva[h]])

    results = {}
    for h in HORIZONS_NS:
        a, b = OKtr[h], OKva[h]
        ytr, yva = Ytr[h][a], Yva[h][b]
        res = results[h] = {"share_moving_valid": float(np.mean(yva != 0))}

        # weighted-mid baseline: one slope on wmid_dev
        x = Xtr[a, wmid].astype(np.float64)
        beta = float(x @ ytr / (x @ x))
        res["weighted_mid"] = {"beta": beta, "r2_valid": r2(yva, beta * Xva[b, wmid])}

        # ridge
        if stage == "valid":
            scores = {al: r2(yva, Xva[b] @ w + c) for al in RIDGE_ALPHAS for w, c in [fit_ridge(Xtr[a], ytr, al)]}
            alpha = max(scores, key=scores.get)
        else:
            alpha = chosen[h]["linear"]["alpha"]
        w, c = fit_ridge(Xtr[a], ytr, alpha)
        res["linear"] = {"alpha": alpha, "r2_valid": r2(yva, Xva[b] @ w + c), "w": w.tolist(), "b": c}

        # trees
        for name, spec in TREES.items():
            if stage == "valid":
                best, best_s = None, -np.inf
                keys = list(spec["grid"])
                ta = a[sub]
                for combo in itertools.product(*spec["grid"].values()):
                    params = dict(zip(keys, combo))
                    m = lgb.LGBMRegressor(n_estimators=spec["n_estimators"], subsample=0.8, subsample_freq=1,
                                          colsample_bytree=0.8, random_state=SEED, verbose=-1, n_jobs=-1, **params)
                    m.fit(Xtr[sub][ta], Ytr[h][sub][ta])
                    s = r2(yva, m.predict(Xva[b]))
                    if s > best_s:
                        best, best_s = params, s
            else:
                best = chosen[h][name]["params"]
            m = lgb.LGBMRegressor(n_estimators=spec["n_estimators"], subsample=0.8, subsample_freq=1,
                                  colsample_bytree=0.8, random_state=SEED, verbose=-1, n_jobs=-1, **best)
            m.fit(Xtr[a], ytr)
            m.booster_.save_model(str(out / f"{name}_{h}.txt"))
            res[name] = {"params": best, "r2_valid": r2(yva, m.predict(Xva[b]))}
        print(f"{h:>6}  wmid {res['weighted_mid']['r2_valid']:.4f}  linear {res['linear']['r2_valid']:.4f}  "
              f"small {res['trees_small']['r2_valid']:.4f}  big {res['trees_big']['r2_valid']:.4f}  "
              f"({time.time() - t0:.0f}s)", flush=True)

    meta = {"stage": stage, "features": names, "train_days": TRAIN + (VALID if stage == "final" else []),
            "valid_days": VALID, "seed": SEED, "tune_rows": TUNE_ROWS}
    (out / "results.json").write_text(json.dumps(results, indent=1))
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"done in {time.time() - t0:.0f}s. In stage 'final' the validation R^2 is in-sample.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "valid")
