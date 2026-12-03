"""Can the round-2 result be trusted? Validation window only, cached models. The test window is not touched.

A. No peeking in the simulation: each shift uses only market messages already delivered at that latency.
B. Placebos and sanity: shuffled signals (same fire rate), the signal reversed, and a perfect-foresight signal.
C. Where the P&L gain comes from: trading gross vs rebates, fill counts.
D. A stricter fill model (no queue shrinking when the displayed size drops).
E. A fine latency sweep from 0 to 1 ms (explains the 0 ms oddity, finds the crossover).
F. Bootstrap robustness: block length, share of blocks that improve, first vs second half of validation.
G. Feed flicker: next moves that reverse within 1 ms, and accuracy without them.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from checks import CELLS, load_engine  # noqa: E402

T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


def main():
    g = load_engine(*CELLS)
    np, pd = g["np"], g["pd"]
    pd.set_option("display.width", 220, "display.precision", 3)
    CFG, TICK = g["CFG"], g["TICK"]
    tape = g["load_tape"](g["TAPE_PATH"])
    ev = g["to_events"](tape)
    t = ev["t"]
    tape_key = g["file_hash"](g["TAPE_PATH"])
    F = g["build_features"](ev, tape_key)
    prep = g["nn_prep"](F, t)
    dk = g["data_key"](tape_key)
    val_rows = g["block_rows"](t, F, "val")
    rng = np.random.default_rng(CFG["seed"])

    # the three models from the latency sweep, fire rate 30% of training events
    def shift_array(target, name, params=None, fire=0.30):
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
        tr = np.random.default_rng(1).choice(np.flatnonzero(m["train"]), 200_000, replace=False)
        c = g["fire_thresholds"](sc(tr), [fire])[fire]
        s = sc(val_rows)
        arr = np.zeros(len(t), dtype=np.int8)
        arr[val_rows] = np.where(np.abs(s) > c, np.sign(s), 0).astype(np.int8)
        return arr, s

    nn_arr, nn_score = shift_array("next_move", "NN10")
    w2_arr, _ = shift_array("h100ms", "W2", {"learning_rate": 0.005, "min_data_in_leaf": 500})
    lin_arr, _ = shift_array("h1s", "linear")
    log("models scored")

    b1, b2 = (x / 1e6 for x in g["split_masks"](t, F, "h1s")["bounds_us"])
    sub = g["slice_tape"](tape, b1, b2)
    QB = g["QueueBroker"]

    class StrictQueueBroker(QB):
        """CS3 queue model without the shrink: shares ahead of us only go down when trades hit our price."""
        def _on_quote(self):
            pass

    def run(arr, L, broker=QB):
        cfg = {} if arr is None else {"shift": g["shift_from"](sub, arr, L)}
        return g["run"](sub, cfg, broker_cls=broker, latency_ms=L)

    def blocks(fills, block_s):
        edges = np.arange(b1, b2 + 1e-9, block_s)
        if len(fills) == 0:
            return np.zeros(len(edges) - 1)
        return np.diff(g["pnl_path"](sub, fills, rho=g["RHO"], grid=edges)["pnl"].values)

    def boot(d, n=4000):
        s = d[rng.integers(0, len(d), (n, len(d)))].sum(1)
        return np.quantile(s, 0.025), np.quantile(s, 0.975)

    # ---------------------------------------------------------------- A
    log("A. causality of the simulated shift")
    for L in (0.0, 0.1, 1.0):
        seen = {"n": 0, "t": -np.inf, "bad": 0, "calls": 0, "max_j_minus_seen": -10**9}

        class Rec(QB):
            def _deliver(self, tt, messages):
                out = super()._deliver(tt, messages)
                for msg in out:
                    if isinstance(msg, (g["QuoteUpdate"], g["TradePrint"])):
                        seen["n"] += 1
                        seen["t"] = max(seen["t"], msg.time)
                return out

        base_f = g["shift_from"](sub, nn_arr, L)
        T = sub["t"]

        def f(broker, base_f=base_f, T=T, L=L):
            seen["calls"] += 1
            j = min(broker._i - 1, int(np.searchsorted(T, broker.now - L / 1000, side="right")) - 1)
            # j counts from 0, so j + 1 events are used; that many market messages must have been delivered
            if j + 1 > seen["n"] or (j >= 0 and T[j] > seen["t"]):
                seen["bad"] += 1
            seen["max_j_minus_seen"] = max(seen["max_j_minus_seen"], j + 1 - seen["n"])
            return base_f(broker)

        g["run"](sub, {"shift": f}, broker_cls=Rec, latency_ms=L)
        log(f"   latency {L} ms: {seen['calls']:,} decisions, {seen['bad']} used an undelivered event "
            f"(max events used minus delivered: {seen['max_j_minus_seen']})")
        assert seen["bad"] == 0

    # ---------------------------------------------------------------- B, C
    log("B/C. placebos, sanity checks, and P&L decomposition (5-minute blocks)")
    up = F["y_next_move"]
    ok = F["ok_next_move"]
    oracle = np.zeros(len(t), dtype=np.int8)
    oracle[val_rows] = np.where(ok[val_rows], np.where(up[val_rows] > 0.5, 1, -1), 0)
    oracle30 = oracle.copy()
    drop = rng.random(len(val_rows)) > 0.30
    oracle30[val_rows[drop]] = 0
    rows = []
    for L in (0.1, 1.0):
        base = run(None, L)
        bb = blocks(base["fills"], 300)
        sb = g["settle"](sub, base["fills"])
        variants = {"NN10 (next_move)": nn_arr, "W2 (h100ms)": w2_arr, "linear (h1s)": lin_arr,
                    "NN10 reversed": -nn_arr, "oracle, 30% of events": oracle30, "oracle, all events": oracle}
        for name, arr in variants.items():
            r = run(arr, L)
            s = g["settle"](sub, r["fills"])
            d = blocks(r["fills"], 300) - bb
            lo, hi = boot(d)
            rows.append({"latency_ms": L, "variant": name, "diff_net": s["net"] - sb["net"],
                         "diff_gross": s["gross"] - sb["gross"], "diff_rebates": s["rebates"] - sb["rebates"],
                         "fills": len(r["fills"]), "B0_fills": len(base["fills"]), "ci_lo": lo, "ci_hi": hi,
                         "blocks_better": f"{int((d > 0).sum())}/{len(d)}"})
        placebo = []
        for k in range(20):
            arr = np.zeros(len(t), dtype=np.int8)
            arr[val_rows] = np.random.default_rng(100 + k).permutation(nn_arr[val_rows])
            placebo.append(g["settle"](sub, run(arr, L)["fills"])["net"] - sb["net"])
        placebo = np.array(placebo)
        real = rows[-6]["diff_net"]
        rows.append({"latency_ms": L, "variant": "shuffled NN10 signal x20 (mean)", "diff_net": placebo.mean(),
                     "ci_lo": placebo.min(), "ci_hi": placebo.max(),
                     "blocks_better": f"real beats {int((real > placebo).sum())}/20"})
        log(f"   latency {L} ms done")
    out = pd.DataFrame(rows)
    print("   (for the shuffled row, ci_lo/ci_hi are the min/max of the 20 shuffles)")
    print(out.to_string(index=False))

    # ---------------------------------------------------------------- D
    log("D. stricter fill model")
    rows = []
    for L in (0.1, 1.0):
        for broker_name, br in (("CS3 queue", QB), ("strict queue", StrictQueueBroker)):
            base = run(None, L, br)
            bb = blocks(base["fills"], 300)
            nb = g["settle"](sub, base["fills"])["net"]
            for name, arr in (("NN10 (next_move)", nn_arr), ("linear (h1s)", lin_arr)):
                r = run(arr, L, br)
                d = blocks(r["fills"], 300) - bb
                lo, hi = boot(d)
                rows.append({"latency_ms": L, "fill_model": broker_name, "B0_net": nb, "variant": name,
                             "diff_net": g["settle"](sub, r["fills"])["net"] - nb, "ci_lo": lo, "ci_hi": hi})
    print(pd.DataFrame(rows).to_string(index=False))

    # ---------------------------------------------------------------- E
    log("E. fine latency sweep, B0 and NN10")
    rows = []
    for L in (0.0, 0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0):
        base = run(None, L)
        r = run(nn_arr, L)
        nb = g["settle"](sub, base["fills"])["net"]
        d = blocks(r["fills"], 300) - blocks(base["fills"], 300)
        lo, hi = boot(d)
        rows.append({"latency_ms": L, "B0_net": nb, "B0_fills": len(base["fills"]),
                     "NN10_net": g["settle"](sub, r["fills"])["net"], "NN10_fills": len(r["fills"]),
                     "diff": g["settle"](sub, r["fills"])["net"] - nb, "ci_lo": lo, "ci_hi": hi})
    print(pd.DataFrame(rows).to_string(index=False))

    # ---------------------------------------------------------------- F
    log("F. bootstrap robustness and validation halves, NN10 at 0.1 ms")
    base, r = run(None, 0.1), run(nn_arr, 0.1)
    for bs in (180, 300, 600):
        d = blocks(r["fills"], bs) - blocks(base["fills"], bs)
        lo, hi = boot(d)
        print(f"   {bs // 60:2d}-min blocks: n={len(d)}, diff {d.sum():.3f}, 95% CI [{lo:.3f}, {hi:.3f}], "
              f"blocks better {int((d > 0).sum())}/{len(d)}")
    d = blocks(r["fills"], 300) - blocks(base["fills"], 300)
    h = len(d) // 2
    print(f"   first half of validation: diff {d[:h].sum():.3f}, second half: {d[h:].sum():.3f}")
    m = g["split_masks"](t, F, "next_move")
    va = np.flatnonzero(m["val"])
    sc = nn_score[np.searchsorted(val_rows, va)]
    acc = (sc > 0) == (up[va] > 0.5)
    hv = len(va) // 2
    print(f"   NN10 next_move accuracy: first half {acc[:hv].mean():.4f}, second half {acc[hv:].mean():.4f}")

    # ---------------------------------------------------------------- G
    log("G. feed flicker")
    j = np.searchsorted(F["mid_t"], t[va], side="right")
    nxt = np.clip(j + 1, 0, len(F["mid_t"]) - 1)
    flick = (F["mid_x"][nxt] == F["m2"][va]) & (F["mid_t"][nxt] - F["mid_t"][j] < 1000)
    print(f"   next move reverses within 1 ms: {flick.mean():.3f} of rows; "
          f"NN10 accuracy on those {acc[flick].mean():.4f}, on the rest {acc[~flick].mean():.4f}")
    log("done")


if __name__ == "__main__":
    main()
