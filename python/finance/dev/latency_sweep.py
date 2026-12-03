"""Does the signal pay once latency is small? Validation window only, cached models.
P&L difference vs B0 at the same latency, with a paired block bootstrap over 5-minute blocks.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from checks import CELLS, load_engine  # noqa: E402

LATENCIES_MS = [0.0, 0.1, 1.0, 5.0]
MODELS = [("next_move", "NN10", None), ("next_move", "W2", {"learning_rate": 0.01, "min_data_in_leaf": 5000}),
          ("h100ms", "NN10", None), ("h100ms", "W2", {"learning_rate": 0.005, "min_data_in_leaf": 500}),
          ("h1s", "linear", None)]
FIRE = 0.30
BLOCK_S, N_BOOT = 300, 4000


def main():
    g = load_engine(*CELLS)
    np, pd = g["np"], g["pd"]
    pd.set_option("display.width", 200, "display.precision", 3)
    CFG = g["CFG"]
    tape = g["load_tape"](g["TAPE_PATH"])
    ev = g["to_events"](tape)
    t = ev["t"]
    tape_key = g["file_hash"](g["TAPE_PATH"])
    F = g["build_features"](ev, tape_key)
    prep = g["nn_prep"](F, t)
    dk = g["data_key"](tape_key)
    val_rows = g["block_rows"](t, F, "val")
    rng = np.random.default_rng(CFG["seed"])

    shifts = {}
    for target, name, params in MODELS:
        kind = CFG["targets"][target]["kind"]
        m = g["split_masks"](t, F, target)
        y = F[f"y_{target}"]
        key = g["key_of"](dk, target)
        if name == "linear":
            lin = g["fit_linear"](F["X"], y, m, kind)
            sc = lambda idx: g["linear_score"](lin, F["X"][idx])
        elif name.startswith("NN"):
            net = g["train_nn"](prep, y, m, kind, CFG["nn"]["windows"][name], key)
            sc = lambda idx: g["nn_score"](net, prep, idx)
        else:
            b = g["fit_trees"](F["X"], y, m, key, params, kind)
            tm = {"booster": b, "k": CFG["sizes"][name], "kind": kind}
            sc = lambda idx: g["tree_score"](tm, F["X"][idx])
        tr = rng.choice(np.flatnonzero(m["train"]), 200_000, replace=False)
        c = g["fire_thresholds"](sc(tr), [FIRE])[FIRE]
        s = sc(val_rows)
        arr = np.zeros(len(t), dtype=np.int8)
        arr[val_rows] = np.where(np.abs(s) > c, np.sign(s), 0).astype(np.int8)
        shifts[(target, name)] = arr
        print(f"scored {target} {name}", flush=True)

    b1, b2 = (x / 1e6 for x in g["split_masks"](t, F, "h1s")["bounds_us"])
    sub = g["slice_tape"](tape, b1, b2)
    edges = np.arange(b1, b2 + 1e-9, BLOCK_S)

    def blocks(fills):
        if len(fills) == 0:
            return np.zeros(len(edges) - 1)
        p = g["pnl_path"](sub, fills, rho=g["RHO"], grid=edges)["pnl"].values
        return np.diff(p)

    rows = []
    for L in LATENCIES_MS:
        base = g["run"](sub, {}, broker_cls=g["QueueBroker"], latency_ms=L)
        bb = blocks(base["fills"])
        rows.append({"latency_ms": L, "variant": "B0", "net": g["settle"](sub, base["fills"])["net"],
                     "fills": len(base["fills"])})
        for (target, name), arr in shifts.items():
            cfg = {"shift": g["shift_from"](sub, arr, L)}
            res = g["run"](sub, cfg, broker_cls=g["QueueBroker"], latency_ms=L)
            d = blocks(res["fills"]) - bb
            boot = d[rng.integers(0, len(d), (N_BOOT, len(d)))].sum(1)
            f = res["fills"]
            rows.append({"latency_ms": L, "variant": f"{target}/{name}", "net": g["settle"](sub, f)["net"],
                         "fills": len(f), "diff_vs_B0": d.sum(),
                         "ci_lo": np.quantile(boot, 0.025), "ci_hi": np.quantile(boot, 0.975),
                         "markout_5s": float((f["sign"] * (g["mid_at"](sub, f["t"].values + 5) - f["price"])).mean())})
        print(f"latency {L} ms done", flush=True)
    out = pd.DataFrame(rows)
    print(f"\nValidation window {b1 / 3600:.3f}h-{b2 / 3600:.3f}h, shift fires on {FIRE:.0%} of training events, "
          f"{len(edges) - 1} blocks of {BLOCK_S // 60} min (diff excludes the end-of-window flatten):")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
