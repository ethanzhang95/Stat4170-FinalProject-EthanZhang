"""Parity: the C++ replay's forecasts against the Python models on the exported rows of one day
(plan v10, Section 5.3, correctness). Run after hp_replay for that day.

  python/finance/.venv/bin/python python/mbo/check_parity.py <day> <stage> <replay_dir>

Layout changes must give identical forecasts (flat vs pointer trees). Arithmetic changes may differ a
little (LightGBM sums in its own order, the MLP trains in float32, mlp_f32 runs in float32).
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from dataset import Day  # noqa: E402

TOL = {"wmid": 1e-6, "linear": 1e-6, "trees_small": 1e-6, "trees_big": 1e-6, "trees_small_ptr": 1e-6,
       "trees_big_ptr": 1e-6, "mlp": 1e-4, "mlp_f32": 1e-3,
       "trees_small_fast": 1e-6, "trees_big_fast": 1e-6, "mlp_fast": 1e-3}   # fast = bit-exact with flat trees / mlp_f32


def mlp_numpy(npz, X, H):
    z = np.load(npz)
    Z = np.concatenate([X, H], axis=1).astype(np.float64)
    Z = (np.sign(Z) * np.log1p(np.abs(Z)) - z["mu"]) / z["sd"]
    a = np.maximum(Z @ z["0_weight"].T + z["0_bias"], 0)
    a = np.maximum(a @ z["2_weight"].T + z["2_bias"], 0)
    return (a @ z["4_weight"].T + z["4_bias"]).ravel()


def main(day, stage, replay_dir):
    D = Day(day)
    X, H = np.asarray(D.X, np.float64), np.asarray(D.H, np.float64)
    src = Path("data/models") / stage
    res = json.loads((src / "results.json").read_text())
    names = D.names
    bad = 0
    for f in sorted(Path(replay_dir).glob("*.pred.f32")):
        model, h = f.name.removesuffix(".pred.f32").rsplit("_", 1)
        cpp = np.fromfile(f, np.float32).astype(np.float64)[D.rg]
        base = model.removesuffix("_ptr").removesuffix("_fast")
        if base == "wmid":
            py = res[h]["weighted_mid"]["beta"] * X[:, names.index("wmid_dev")]
        elif base == "linear":
            py = X @ np.asarray(res[h]["linear"]["w"]) + res[h]["linear"]["b"]
        elif base.startswith("trees"):
            py = lgb.Booster(model_file=str(src / f"{base}_{h}.txt")).predict(X.astype(np.float32))
        else:
            py = mlp_numpy(src / f"mlp_{h}.npz", X, H)
        py32 = py.astype(np.float32).astype(np.float64)      # C++ stores forecasts as float32
        err = np.abs(cpp - py32) / np.maximum(1.0, np.abs(py32))
        ok = err.max() <= TOL[model]
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} {model:16s} {h:>6}  rows {len(cpp):,}  worst relative difference {err.max():.2e}")
    print("all match" if bad == 0 else f"{bad} model(s) outside tolerance")
    return bad


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]) != 0)
