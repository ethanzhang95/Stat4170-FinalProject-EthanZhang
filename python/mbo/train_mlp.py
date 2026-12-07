"""Train the MLP for every horizon (plan v10, Section 3.3), on the Mac GPU (MPS) when available.

Inputs: the 52 features plus the last 16 events (7 numbers each), 164 in all. Each input goes through
a signed log, sign(x) * log1p(|x|), then is standardized with training statistics (the same recipe as
SeqMLP in python/finance/dev/engine.py). Network: 164 -> W -> W -> 1 with ReLU, W tuned in {32, 64}.
Loss: mean squared error on the mid move in ticks.

Stage "valid": train on a sample of training-day rows, pick W and the number of epochs by validation R^2.
Stage "final": retrain with the chosen W and epochs on training + validation rows.
Saves data/models/<stage>/mlp_<h>.npz (weights, input mean and scale) and mlp_results.json.

Run from Stat4170-FinalProject:
  python/finance/.venv/bin/python python/mbo/train_mlp.py valid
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

SEED = 4170
OUT = Path("data/models")
TRAIN_ROWS = 4_000_000
WIDTHS = [32, 64]
MAX_EPOCHS = 6
BATCH = 4096
LR = 1e-3
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def load(days, max_rows, seed):
    days = [Day(d) for d in days]
    n = sum(len(d.rg) for d in days)
    keep = np.zeros(n, bool)
    keep[np.random.default_rng(seed).choice(n, min(max_rows, n), replace=False)] = True
    Z, Y, OK, start = [], {h: [] for h in HORIZONS_NS}, {h: [] for h in HORIZONS_NS}, 0
    for d in days:
        idx = np.flatnonzero(keep[start:start + len(d.rg)])
        start += len(d.rg)
        Z.append(np.concatenate([np.asarray(d.X[idx]), np.asarray(d.H[idx])], axis=1))
        for h, ns in HORIZONS_NS.items():
            y, ok = d.target(ns, idx)
            Y[h].append(y)
            OK[h].append(ok)
    return np.concatenate(Z), {h: np.concatenate(v) for h, v in Y.items()}, {h: np.concatenate(v) for h, v in OK.items()}


def net(n_in, w):
    return nn.Sequential(nn.Linear(n_in, w), nn.ReLU(), nn.Linear(w, w), nn.ReLU(), nn.Linear(w, 1))


def predict(model, Z, batch=262144):
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(Z[i:i + batch]).squeeze(-1).float().cpu().numpy() for i in range(0, len(Z), batch)])


def r2(y, p):
    return float(1 - np.sum((y - p) ** 2) / np.sum(y ** 2))


def train_one(Ztr, ytr, Zva, yva, w, epochs, seed):
    """Train for `epochs`, returning the model state and validation R^2 after each epoch."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    model = net(Ztr.shape[1], w).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    yt = torch.from_numpy(ytr.astype(np.float32)).to(DEVICE)
    states, scores = [], []
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(Ztr), generator=g).to(DEVICE)
        for i in range(0, len(Ztr), BATCH):
            j = perm[i:i + BATCH]
            loss = torch.mean((model(Ztr[j]).squeeze(-1) - yt[j]) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
        states.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        scores.append(r2(yva, predict(model, Zva)) if Zva is not None else float("nan"))
    return model, states, scores


def main(stage):
    t0 = time.time()
    out = OUT / stage
    out.mkdir(parents=True, exist_ok=True)
    Ztr, Ytr, OKtr = load(TRAIN + (VALID if stage == "final" else []), TRAIN_ROWS, SEED)
    Zva, Yva, OKva = load(VALID, 10**9, SEED)
    Ztr, Zva = slog(Ztr), slog(Zva)
    mu, sd = Ztr.mean(0), np.maximum(Ztr.std(0), 1e-6)
    Ttr = torch.from_numpy(((Ztr - mu) / sd).astype(np.float32)).to(DEVICE)
    Tva = torch.from_numpy(((Zva - mu) / sd).astype(np.float32)).to(DEVICE)
    del Ztr, Zva
    print(f"{len(Ttr):,} train and {len(Tva):,} validation rows on {DEVICE}, {time.time() - t0:.0f}s", flush=True)
    chosen = json.loads((OUT / "valid" / "mlp_results.json").read_text()) if stage == "final" else {}

    results = {}
    for h in HORIZONS_NS:
        a, b = torch.from_numpy(OKtr[h]).to(DEVICE), torch.from_numpy(OKva[h]).to(DEVICE)
        ytr, yva = Ytr[h][OKtr[h]], Yva[h][OKva[h]]
        if stage == "valid":
            best = None
            for w in WIDTHS:
                _, states, scores = train_one(Ttr[a], ytr, Tva[b], yva, w, MAX_EPOCHS, SEED)
                e = int(np.argmax(scores))
                if best is None or scores[e] > best["r2_valid"]:
                    best = {"width": w, "epochs": e + 1, "r2_valid": scores[e], "curve": scores, "state": states[e]}
        else:
            c = chosen[h]
            _, states, scores = train_one(Ttr[a], ytr, Tva[b], yva, c["width"], c["epochs"], SEED)
            best = {"width": c["width"], "epochs": c["epochs"], "r2_valid": scores[-1], "curve": scores, "state": states[-1]}
        st = best.pop("state")
        np.savez(out / f"mlp_{h}.npz", mu=mu, sd=sd,
                 **{k.replace(".", "_"): v.numpy().astype(np.float64) for k, v in st.items()})
        results[h] = best
        print(f"{h:>6}  width {best['width']}  epochs {best['epochs']}  R2 {best['r2_valid']:.4f}  "
              f"curve {np.round(best['curve'], 4).tolist()}  ({time.time() - t0:.0f}s)", flush=True)
    (out / "mlp_results.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "valid")
