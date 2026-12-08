"""Train the MLP for every horizon (plan v10, Section 3.3), on the Mac GPU (MPS) when available.

Inputs: the 52 features plus the last 16 events (7 numbers each), 164 in all. Each input goes through
a signed log, sign(x) * log1p(|x|), then is standardized with training statistics (the same recipe as
SeqMLP in python/finance/dev/engine.py). Network: 164 -> W -> W -> 1 with ReLU, W tuned in {32, 64}.
Loss: mean squared error on the mid move in ticks.

Every model uses ALL exported rows of its days, the same rows the trees are fitted on. Everything
stays float32 so the 12.7 million x 164 inputs fit in memory (about 8 GB).

Seeds: each setting is trained with SEEDS. Stage "valid" picks W and the number of epochs by the
validation R^2 averaged over the seeds, so the choice doesn't ride on one lucky run. Stage "final"
retrains the chosen setting on training + validation rows with every seed. The deployed model is the
one from the first seed (fixed in advance); the others measure the spread across seeds.

Saves data/models/<stage>/mlp_<h>.npz (first seed) and mlp_results.json (every seed's curve).

Run from Stat4170-FinalProject:
  python/finance/.venv/bin/python python/mbo/train_mlp.py valid
  python/finance/.venv/bin/python python/mbo/train_mlp.py final
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
from dataset import HORIZONS_NS, TRAIN, VALID, Day  # noqa: E402

SEEDS = [4170, 4171, 4172]
OUT = Path("data/models")
WIDTHS = [32, 64]
MAX_EPOCHS = 6
BATCH = 4096
LR = 1e-3
CHUNK = 1 << 20
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def load(days):
    """All rows of the days: inputs (float32, n x 164), targets and masks for every horizon."""
    days = [Day(d) for d in days]
    n = sum(len(d.rg) for d in days)
    nx, nh = days[0].X.shape[1], days[0].H.shape[1]
    Z = np.empty((n, nx + nh), np.float32)
    Y, OK, i = {h: [] for h in HORIZONS_NS}, {h: [] for h in HORIZONS_NS}, 0
    for d in days:
        m = len(d.rg)
        Z[i:i + m, :nx] = d.X
        Z[i:i + m, nx:] = d.H
        i += m
        for h, ns in HORIZONS_NS.items():
            y, ok = d.target(ns)
            Y[h].append(y.astype(np.float32))
            OK[h].append(ok)
    for a in range(0, n, CHUNK):                       # signed log, in place
        z = Z[a:a + CHUNK]
        np.multiply(np.sign(z), np.log1p(np.abs(z)), out=z)
    return Z, {h: np.concatenate(v) for h, v in Y.items()}, {h: np.concatenate(v) for h, v in OK.items()}


def moments(Z):
    s, s2 = np.zeros(Z.shape[1]), np.zeros(Z.shape[1])
    for a in range(0, len(Z), CHUNK):
        z = Z[a:a + CHUNK].astype(np.float64)
        s += z.sum(0)
        s2 += (z * z).sum(0)
    mu = s / len(Z)
    return mu.astype(np.float32), np.sqrt(np.maximum(s2 / len(Z) - mu * mu, 1e-12)).astype(np.float32)


def standardize(Z, mu, sd):
    for a in range(0, len(Z), CHUNK):
        Z[a:a + CHUNK] -= mu
        Z[a:a + CHUNK] /= sd


def net(n_in, w):
    return nn.Sequential(nn.Linear(n_in, w), nn.ReLU(), nn.Linear(w, w), nn.ReLU(), nn.Linear(w, 1))


def predict(model, Z, batch=262144):
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(Z[i:i + batch]).squeeze(-1).float().cpu().numpy() for i in range(0, len(Z), batch)])


def r2(y, p):
    return float(1 - np.sum((y - p) ** 2) / np.sum(y ** 2))


def train_one(T, rows, y, Tva, yva, w, epochs, seed):
    """Train on T[rows] for `epochs` (rows index into T, so no copy of the inputs is made).
    Returns each epoch's weights and validation R^2."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    model = net(T.shape[1], w).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    rows_t = torch.from_numpy(rows).to(DEVICE)
    yt = torch.from_numpy(y).to(DEVICE)
    states, scores = [], []
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(rows), generator=g).to(DEVICE)
        for i in range(0, len(rows), BATCH):
            j = perm[i:i + BATCH]
            loss = torch.mean((model(T[rows_t[j]]).squeeze(-1) - yt[j]) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
        states.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        scores.append(r2(yva, predict(model, Tva)))
    return states, scores


def save(path, mu, sd, state):
    np.savez(path, mu=mu.astype(np.float64), sd=sd.astype(np.float64),
             **{k.replace(".", "_"): v.numpy().astype(np.float64) for k, v in state.items()})


def main(stage):
    t0 = time.time()
    out = OUT / stage
    out.mkdir(parents=True, exist_ok=True)
    Ztr, Ytr, OKtr = load(TRAIN + (VALID if stage == "final" else []))
    Zva, Yva, OKva = load(VALID)
    mu, sd = moments(Ztr)
    standardize(Ztr, mu, sd)
    standardize(Zva, mu, sd)
    T = torch.from_numpy(Ztr).to(DEVICE)
    Tva_all = torch.from_numpy(Zva).to(DEVICE)
    del Ztr, Zva
    print(f"{len(T):,} train and {len(Tva_all):,} validation rows on {DEVICE}, {time.time() - t0:.0f}s", flush=True)
    chosen = json.loads((OUT / "valid" / "mlp_results.json").read_text()) if stage == "final" else {}

    results = {}
    for h in HORIZONS_NS:
        rows = np.flatnonzero(OKtr[h])
        ytr = Ytr[h][rows]
        b = torch.from_numpy(OKva[h]).to(DEVICE)
        Tva, yva = Tva_all[b], Yva[h][OKva[h]].astype(np.float64)
        widths = WIDTHS if stage == "valid" else [chosen[h]["width"]]
        epochs = MAX_EPOCHS if stage == "valid" else chosen[h]["epochs"]
        runs = {w: [train_one(T, rows, ytr, Tva, yva, w, epochs, s) for s in SEEDS] for w in widths}
        mean_curve = {w: np.mean([sc for _, sc in runs[w]], axis=0) for w in widths}
        if stage == "valid":
            w = max(widths, key=lambda k: mean_curve[k].max())
            e = int(np.argmax(mean_curve[w]))
        else:
            w, e = widths[0], epochs - 1
        per_seed = [sc[e] for _, sc in runs[w]]
        save(out / f"mlp_{h}.npz", mu, sd, runs[w][0][0][e])
        results[h] = {"width": w, "epochs": e + 1, "r2_valid": per_seed[0], "r2_valid_seeds": per_seed,
                      "r2_valid_mean": float(np.mean(per_seed)), "r2_valid_sd": float(np.std(per_seed)),
                      "curves": {str(k): [list(map(float, sc)) for _, sc in runs[k]] for k in widths}}
        print(f"{h:>6}  width {w}  epochs {e + 1}  R2 by seed {np.round(per_seed, 4).tolist()}  "
              f"mean {np.mean(per_seed):.4f}  ({time.time() - t0:.0f}s)", flush=True)
    (out / "mlp_results.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "valid")
