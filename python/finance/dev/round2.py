"""Round 2: new features, three targets, linear / trees W1-W3 / sequence MLPs, validation-only report
and a validation-window P&L test. The test window is not touched.

    .venv/bin/python dev/round2.py           # full run
    .venv/bin/python dev/round2.py --quick   # tiny grid, 1 epoch, short P&L window: checks the code paths
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from checks import CELLS, load_engine  # noqa: E402

QUICK = "--quick" in sys.argv
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def main():
    g = load_engine(*CELLS)
    np, pd = g["np"], g["pd"]
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.precision", 4)
    CFG = g["CFG"]
    if QUICK:
        CFG["tree_grid"] = {"learning_rate": [0.05], "min_data_in_leaf": [5000]}
        CFG["n_trees"], CFG["sizes"] = 64, {"W1": 8, "W2": 32, "W3": 64}
        CFG["nn"]["max_epochs"] = 1
        CFG["logit_Cs"], CFG["ridge_alphas"] = [1e-2], [1e3]

    tape = g["load_tape"](g["TAPE_PATH"])
    ev = g["to_events"](tape)
    t = ev["t"]
    tape_key = g["file_hash"](g["TAPE_PATH"])
    F = g["build_features"](ev, tape_key)
    dk = g["data_key"](tape_key)
    prep = g["nn_prep"](F, t)
    log(f"tape {tape_key}, features {F['X'].shape}, events {F['E'].shape}")

    masks = {name: g["split_masks"](t, F, name) for name in CFG["targets"]}
    common = np.logical_and.reduce([masks[n]["val"] for n in CFG["targets"]])
    up = F["y_next_move"] > 0.5
    val_rows = g["block_rows"](t, F, "val")
    rng = np.random.default_rng(CFG["seed"])
    log(f"common validation rows {common.sum():,}, validation events {len(val_rows):,}")

    results, shifts, grids = [], {}, {}
    for target, spec in CFG["targets"].items():
        kind, m, y = spec["kind"], masks[target], F[f"y_{target}"]
        key = g["key_of"](dk, target)
        log(f"=== {target} ({kind}): train {m['train'].sum():,}, val {m['val'].sum():,}")
        if kind == "reg":
            log(f"  label sd (train) {y[m['train']].std():.3f} ticks, share nonzero {np.mean(y[m['train']] != 0):.3f}")
        else:
            log(f"  share up (train) {y[m['train']].mean():.3f}, (val) {y[m['val']].mean():.3f}")

        linear = g["fit_linear"](F["X"], y, m, kind)
        log(f"  linear: penalty {linear['param']}  val loss by penalty "
            f"{ {k: round(v, 5) for k, v in linear['val_loss_by_param'].items()} }")
        grid, trees = g["tune_trees"](F["X"], y, m, key, kind)
        grids[target] = grid
        log("  tree grid, validation loss:\n" +
            grid.pivot_table(index=["learning_rate", "min_data_in_leaf"], columns="size", values="val_loss").to_string())
        log("  chosen trees:\n" + g["tree_stats"](trees).to_string())
        g["export_models"](target, trees, linear, key)
        nets = {}
        for name, w in CFG["nn"]["windows"].items():
            nets[name] = g["train_nn"](prep, y, m, kind, w, key)
            log(f"  {name}: validation loss by epoch {[round(v, 5) for v in nets[name]['history']]}")

        scorers = {"linear": lambda idx: g["linear_score"](linear, F["X"][idx])}
        for name, tm in trees.items():
            scorers[name] = lambda idx, tm=tm: g["tree_score"](tm, F["X"][idx])
        for name, net in nets.items():
            scorers[name] = lambda idx, net=net: g["nn_score"](net, prep, idx)

        tr_sample = rng.choice(np.flatnonzero(m["train"]), min(200_000, m["train"].sum()), replace=False)
        cidx = np.flatnonzero(common)
        for name, sc in scorers.items():
            thr = g["fire_thresholds"](sc(tr_sample))
            s_common = sc(cidx)
            q = g["quality"](s_common, y[cidx], kind, up[cidx], thr)
            results.append({"target": target, "model": name, **q,
                            **{f"thr@{r:.0%}": c for r, c in thr.items()}})
            s_val = sc(val_rows)
            for rate, c in thr.items():
                arr = np.zeros(len(t), dtype=np.int8)
                arr[val_rows] = np.where(np.abs(s_val) > c, np.sign(s_val), 0).astype(np.int8)
                shifts[(target, name, rate)] = arr
        log(f"  scored {len(scorers)} models")

    q = pd.DataFrame(results).set_index(["target", "model"])
    print("\nVALIDATION quality on the rows every target can be scored on "
          "(next_move_hit = the next mid change goes the way the shift leans):")
    print(q.drop(columns=[c for c in q.columns if c.startswith("thr@")]).to_string())

    b1, b2 = (x / 1e6 for x in masks["h1s"]["bounds_us"])
    if QUICK:
        b2 = b1 + 600
    sub = g["slice_tape"](tape, b1, b2)
    log(f"P&L window {b1 / 3600:.3f}h to {b2 / 3600:.3f}h, {len(sub['t']):,} events, "
        f"latency {CFG['pnl_latency_ms']} ms, queue-aware fills")
    pnl = [{"target": "-", "model": "B0", "fire_rate": 0.0, **g["window_pnl"](sub)}]
    log(f"  B0 net {pnl[0]['net']:.2f}, fills {pnl[0]['fills']}")
    for (target, name, rate), arr in shifts.items():
        if QUICK and name not in ("linear", "W1"):
            continue
        r = g["window_pnl"](sub, arr)
        pnl.append({"target": target, "model": name, "fire_rate": rate, **r})
        log(f"  {target:9s} {name:6s} fire {rate:.0%}: net {r['net']:8.2f}, fills {r['fills']}")
    pnl = pd.DataFrame(pnl)
    print("\nVALIDATION-window P&L (CS3 inventory skew + one-tick shift, queue-aware, 1 ms each way):")
    print(pnl.to_string(index=False))

    out = g["CACHE"] / ("round2_quick.json" if QUICK else "round2.json")
    out.write_text(json.dumps({"quality": q.reset_index().to_dict("records"),
                               "pnl": pnl.to_dict("records"),
                               "grids": {k: v.to_dict("records") for k, v in grids.items()}}, default=float))
    log(f"saved {out}")


if __name__ == "__main__":
    main()
