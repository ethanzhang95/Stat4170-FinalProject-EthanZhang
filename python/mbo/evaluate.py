"""Timed scores for every replayed model, day and horizon (plan v10, Section 4).

  python/finance/.venv/bin/python python/mbo/evaluate.py <replay_root> <out.npz> [days...]

<replay_root>/<day>/<model>_<h>.* come from hp_replay. Decision points are every exchange event in
market hours with a known target. For each (day, model, horizon) and each d it stores per-minute
block sums (model squared error, driftless squared error, count), as if instant and timed, so the
bootstrap and the winning rule (analysis.py) never need the raw rows again.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from dataset import HORIZONS_NS, Day  # noqa: E402
from score import TICK2, block_sums, driftless, fair_values, skill, targets  # noqa: E402

D_NS = [1_000, 5_000, 10_000, 20_000, 50_000, 100_000]
D_REF = 10_000


def main(root, out, days=None):
    root = Path(root)
    days = days or sorted(p.name for p in root.iterdir() if p.is_dir())
    store = {}
    for day in days:
        D = Day(day)
        gt, gm = D.gt, D.gm
        open_ns = int(D.manifest["ny_midnight_ns"]) + 34_200_000_000_000
        for h, h_ns in HORIZONS_NS.items():
            s_all = np.arange(len(gt))
            y, ok = targets(gt, gm, s_all, h_ns)
            s, y = s_all[ok], y[ok]
            mid_s = gm[s] / TICK2
            for f in sorted((root / day).glob(f"*_{h}.pred.f32")):
                model = f.name.removesuffix(f"_{h}.pred.f32")
                stem = str(f).removesuffix(".pred.f32")
                pred = np.fromfile(f, np.float32).astype(np.float64)
                src = np.fromfile(stem + ".src.u32", np.uint32).astype(np.int64)
                done = np.fromfile(stem + ".done.i64", np.int64)
                n, den, cnt = block_sums(gt, s, y, fair_values(gt, gm, s, pred, h_ns), mid_s, open_ns)
                store[f"{day}|{model}|{h}|instant"] = n
                store[f"{day}|{h}|den"] = den
                store[f"{day}|{h}|cnt"] = cnt
                line = f"{day} {model:16s} {h:>6}  instant {skill(n, den):.4f}"
                for d in D_NS:
                    base = driftless(gt, gm, s, d)
                    nt, dt, _ = block_sums(gt, s, y, fair_values(gt, gm, s, pred, h_ns, src, done, d), base, open_ns)
                    store[f"{day}|{model}|{h}|d{d}"] = nt
                    store[f"{day}|{h}|den_d{d}"] = dt
                    if d == D_REF:
                        line += f"  timed(d=10us) {skill(nt, dt):.4f}"
                print(line, flush=True)
    np.savez_compressed(out, **store)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:] or None)
