"""Winning rule, bootstrap and break-even horizon (plan v10, Sections 4.4 and 4.6).

  python/finance/.venv/bin/python python/mbo/analysis.py pick  <valid.npz> <valid_replay_root>
  python/finance/.venv/bin/python python/mbo/analysis.py judge <test.npz>  <test_replay_root>

pick  (validation days only): for each model family, the deployed variant (flat or pointer trees,
      double or float MLP: kept only if faster on both median and p99, plan 5.3), then per horizon
      the SMART model (best skill as if instant) and the FAST model (fastest that beats the driftless
      baseline). Saved to data/models/valid/pairs.json before any test day is scored.
judge (test days): the pairs from pick, unchanged. At each horizon and reference d, the fast model
      wins if its timed skill is higher and the 95% paired block-bootstrap interval of the difference
      is above zero, the smart model wins if it's below zero, otherwise a tie. Break-even horizon:
      where the difference crosses zero, interpolated on log(horizon), with its bootstrap interval.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from dataset import HORIZONS_NS  # noqa: E402
from score import bootstrap_diff  # noqa: E402

D_REF = 10_000
D_NS = [1_000, 5_000, 10_000, 20_000, 50_000, 100_000]
FAMILIES = {"wmid": ["wmid"], "linear": ["linear"], "trees_small": ["trees_small", "trees_small_ptr", "trees_small_fast"],
            "trees_big": ["trees_big", "trees_big_ptr", "trees_big_fast"], "mlp": ["mlp", "mlp_f32", "mlp_fast"]}
PAIRS = Path("data/models/valid/pairs.json")
N_BOOT = 4000


def load(npz):
    z = np.load(npz)
    days = sorted({k.split("|")[0] for k in z.files})
    return z, days


def stack(z, days, key):
    """Per-minute block sums for every day, stacked (blocks are the bootstrap units)."""
    return np.concatenate([z[f"{d}|{key}"] for d in days])


def timing(root, days, model, h):
    js = [json.loads((Path(root) / d / f"{model}_{h}.json").read_text()) for d in days]
    return {k: float(np.mean([j["p_ns"][k] for j in js])) for k in ("p50", "p99")}, js[0]["arch"]


def skills(z, days, model, h):
    out = {"instant": 1 - stack(z, days, f"{model}|{h}|instant").sum() / stack(z, days, f"{h}|den").sum()}
    for d in D_NS:
        out[f"d{d}"] = 1 - stack(z, days, f"{model}|{h}|d{d}").sum() / stack(z, days, f"{h}|den_d{d}").sum()
    out["per_day"] = {day: 1 - z[f"{day}|{model}|{h}|d{D_REF}"].sum() / z[f"{day}|{h}|den_d{D_REF}"].sum()
                      for day in days}
    return out


def pick(npz, root):
    z, days = load(npz)
    pairs = {"days": days, "d_ref_ns": D_REF, "horizons": {}}
    for h in HORIZONS_NS:
        fam = {}
        for f, variants in FAMILIES.items():
            best = variants[0]
            tb, _ = timing(root, days, best, h)
            for v in variants[1:]:
                tv, _ = timing(root, days, v, h)
                same = abs(skills(z, days, v, h)["instant"] - skills(z, days, best, h)["instant"]) < 1e-3
                if tv["p50"] < tb["p50"] and tv["p99"] < tb["p99"] and same:
                    best, tb = v, tv
            fam[f] = {"variant": best, "timing_ns": tb, "skill": skills(z, days, best, h)}
        smart = max(fam, key=lambda f: fam[f]["skill"]["instant"])
        ok = [f for f in fam if fam[f]["skill"]["instant"] > 0]
        fast = min(ok, key=lambda f: fam[f]["timing_ns"]["p50"])
        pairs["horizons"][h] = {"smart": smart, "fast": fast, "families": fam}
        print(f"{h:>6}  smart {smart} ({fam[smart]['variant']})  fast {fast} ({fam[fast]['variant']})")
        for f in fam:
            s = fam[f]["skill"]
            print(f"        {f:12s} {fam[f]['variant']:16s} p50 {fam[f]['timing_ns']['p50']:8.0f} ns  "
                  f"instant {s['instant']:.4f}  timed(d=10us) {s[f'd{D_REF}']:.4f}")
    PAIRS.write_text(json.dumps(pairs, indent=1))
    print(f"saved {PAIRS}")


def judge(npz, root):
    z, days = load(npz)
    pairs = json.loads(PAIRS.read_text())
    hs = list(HORIZONS_NS)
    out = {"days": days, "pairs_from": pairs["days"], "horizons": {}}
    draws = []
    for h in hs:
        p = pairs["horizons"][h]
        fv, sv = p["families"][p["fast"]]["variant"], p["families"][p["smart"]]["variant"]
        den = stack(z, days, f"{h}|den_d{D_REF}")
        nf, ns = stack(z, days, f"{fv}|{h}|d{D_REF}"), stack(z, days, f"{sv}|{h}|d{D_REF}")
        diff = (ns.sum() - nf.sum()) / den.sum()                  # skill(fast) - skill(smart)
        b = bootstrap_diff(nf, ns, den, n=N_BOOT)
        draws.append(b)
        lo, hi = np.percentile(b, [2.5, 97.5])
        winner = "tie" if fv == sv else ("fast" if lo > 0 else ("smart" if hi < 0 else "tie"))
        out["horizons"][h] = {"fast": fv, "smart": sv, "diff": diff, "ci95": [lo, hi], "winner": winner,
                              "fast_skill": skills(z, days, fv, h), "smart_skill": skills(z, days, sv, h)}
        print(f"{h:>6}  fast {fv:12s} smart {sv:12s}  skill(fast)-skill(smart) {diff:+.4f}  "
              f"95% CI [{lo:+.4f}, {hi:+.4f}]  winner: {winner}")
    # break-even: first sign change of the difference from + (fast wins) to - (smart wins) along log h
    logh = np.log10([HORIZONS_NS[h] for h in hs])

    def crossing(diffs):
        for i in range(len(diffs) - 1):
            if diffs[i] > 0 >= diffs[i + 1]:
                w = diffs[i] / (diffs[i] - diffs[i + 1])
                return 10 ** (logh[i] + w * (logh[i + 1] - logh[i]))
        return np.nan

    point = crossing([out["horizons"][h]["diff"] for h in hs])
    B = np.vstack(draws).T
    cross = np.array([crossing(row) for row in B])
    found = ~np.isnan(cross)
    out["break_even_ns"] = {"point": None if np.isnan(point) else float(point),
                            "share_of_resamples_crossing": float(found.mean()),
                            "ci95": [float(x) for x in np.percentile(cross[found], [2.5, 97.5])] if found.any() else None}
    print("break-even horizon:", out["break_even_ns"])
    Path(npz).with_suffix(".judged.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"pick": pick, "judge": judge}[sys.argv[1]](sys.argv[2], sys.argv[3])
