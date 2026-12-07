"""Queue race (plan v10, Section 4.5): after each price move, how many real orders join the new best
price before my quote could?

  python/finance/.venv/bin/python python/mbo/queue_race.py <replay_dir_for_day> <day> <horizon> <out.json>

A race starts at every exchange event where the best bid (or best ask) price changes, at its time tau.
Joiners are add (or modify) records on that side at that new best price after tau. They are counted
only while that price is still the best on that side; if it stops being the best before my order
would arrive, I have missed that race. Orders already resting there at tau are reported separately,
because no speed beats them.

My reaction time to a move at event g: the first prediction the queue ran on a book that includes
event g, finished at done (hp_replay), plus d: R = done + d - tau. Place in line = joiners before
tau + R. Assumption (stated in the report): my order doesn't change what other firms do.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from dataset import FEATURES  # noqa: E402

MBO_DTYPE = np.dtype([("length", "u1"), ("rtype", "u1"), ("publisher_id", "<u2"), ("instrument_id", "<u4"),
                      ("ts_event", "<u8"), ("order_id", "<u8"), ("price", "<i8"), ("size", "<u4"),
                      ("flags", "u1"), ("channel_id", "u1"), ("action", "S1"), ("side", "S1"),
                      ("ts_recv", "<u8"), ("ts_in_delta", "<i4"), ("sequence", "<u4")])
assert MBO_DTYPE.itemsize == 56
R_GRID_NS = [100, 300, 1_000, 3_000, 10_000, 30_000, 100_000]
D_NS = [1_000, 5_000, 10_000, 20_000, 50_000, 100_000]


def races(day):
    """Per side: (tau, event index, new best price, orders resting at tau, joiner times per race)."""
    d = FEATURES / day
    gt = np.fromfile(d / "groups_t.i64", np.int64)
    best = {"B": np.fromfile(d / "groups_b.i64", np.int64), "A": np.fromfile(d / "groups_a.i64", np.int64)}
    cnt = {"B": np.fromfile(d / "groups_bc.i32", np.int32), "A": np.fromfile(d / "groups_ac.i32", np.int32)}
    rec = np.memmap(f"data/mbo_bin/mbo/xnas-itch-spy-mbo-{day}.bin", MBO_DTYPE, "r", offset=32)
    out = {}
    for side in ("B", "A"):
        px = best[side]
        g = np.flatnonzero(np.r_[False, px[1:] != px[:-1]] & (px != np.iinfo(np.int64).max))
        # when this price stops being the best on this side (next change), capped at the close
        nxt = np.r_[g[1:], len(gt) - 1]
        until = gt[nxt]
        sel = ((rec["action"] == b"A") | (rec["action"] == b"M")) & (rec["side"] == side.encode())
        a_ts = rec["ts_event"][sel].astype(np.int64)
        a_px = rec["price"][sel]
        order = np.argsort(a_ts, kind="stable")
        a_ts, a_px = a_ts[order], a_px[order]
        joiners = []
        lo = np.searchsorted(a_ts, gt[g], side="right")
        hi = np.searchsorted(a_ts, until, side="left")
        for k in range(len(g)):
            w = slice(lo[k], hi[k])
            joiners.append(a_ts[w][a_px[w] == px[g[k]]] - gt[g[k]])
        out[side] = dict(tau=gt[g], g=g, resting=cnt[side][g], until=until - gt[g], joiners=joiners)
    return out


def place(rc, R):
    """Joiners ahead of an order arriving R ns after tau, and whether the race was already over."""
    ahead = np.array([np.searchsorted(j, r, side="left") for j, r in zip(rc["joiners"], R)])
    missed = R >= rc["until"]
    return ahead, missed


def main(replay_dir, day, horizon, out):
    rcs = races(day)
    res = {"day": day, "horizon_models": horizon, "n_races": {s: int(len(r["g"])) for s, r in rcs.items()}}
    both = {k: np.concatenate([rcs["B"][k], rcs["A"][k]]) for k in ("tau", "g", "resting", "until")}
    both["joiners"] = rcs["B"]["joiners"] + rcs["A"]["joiners"]
    res["resting_at_tau"] = {"mean": float(both["resting"].mean()), "median": float(np.median(both["resting"]))}
    res["curve"] = {}
    for R in R_GRID_NS:
        ahead, missed = place(both, np.full(len(both["g"]), R))
        res["curve"][R] = {"mean_ahead": float(ahead[~missed].mean()), "share_missed": float(missed.mean())}
    res["models"] = {}
    for f in sorted(Path(replay_dir).glob(f"*_{horizon}.done.i64")):
        model = f.name.removesuffix(f"_{horizon}.done.i64")
        src = np.fromfile(str(f).replace(".done.i64", ".src.u32"), np.uint32).astype(np.int64)
        done = np.fromfile(f, np.int64)
        k = np.searchsorted(src, both["g"], side="left")         # first prediction on a book with event g
        ok = k < len(src)
        fin = np.where(ok, done[np.clip(k, 0, len(done) - 1)], np.iinfo(np.int64).max // 2)
        m = {}
        for d in D_NS:
            R = fin - both["tau"] + d
            ahead, missed = place(both, R)
            m[d] = {"mean_ahead": float(ahead[~missed].mean()), "median_ahead": float(np.median(ahead[~missed])),
                    "share_missed": float(missed.mean()), "median_reaction_ns": float(np.median(R))}
        res["models"][model] = m
        r10 = m[10_000]
        print(f"{day} {model:16s} d=10us: reaction {r10['median_reaction_ns'] / 1000:.1f} us, "
              f"{r10['mean_ahead']:.2f} orders ahead, missed {r10['share_missed']:.3f}")
    Path(out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:5])
