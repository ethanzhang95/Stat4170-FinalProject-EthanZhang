"""Is the next_move accuracy real and usable? Validation rows only, cached models.

1. Simple one-feature rules: how much of the accuracy is basic microstructure (queue imbalance, last OFI)?
2. Time until the next mid change: a forecast of a move that lands within the strategy's latency
   can't be acted on, so accuracy is broken down by that gap.
3. Size of the next move: half-tick moves (spread opening or closing on one side) vs full-tick moves.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from checks import CELLS, load_engine  # noqa: E402


def main():
    g = load_engine(*CELLS)
    np, pd = g["np"], g["pd"]
    pd.set_option("display.width", 200, "display.precision", 4)
    tape = g["load_tape"](g["TAPE_PATH"])
    ev = g["to_events"](tape)
    t = ev["t"]
    tape_key = g["file_hash"](g["TAPE_PATH"])
    F = g["build_features"](ev, tape_key)
    col = {n: j for j, n in enumerate(g["FEATURES"])}
    m = g["split_masks"](t, F, "next_move")
    va = np.flatnonzero(m["val"])
    up = F["y_next_move"][va] > 0.5
    gap_ms = (F["end_next_move"][va] - t[va]) / 1000
    j = np.searchsorted(F["mid_t"], t[va], side="right")
    step = np.abs(F["mid_x"][j] - F["m2"][va]) / (2 * g["TICK_PX"])   # size of the next move, ticks

    key = g["key_of"](g["data_key"](tape_key), "next_move")
    net = g["train_nn"](g["nn_prep"](F, t), F["y_next_move"], m, "clf", g["CFG"]["nn"]["windows"]["NN10"], key)
    s_nn = g["nn_score"](net, g["nn_prep"](F, t), va)

    def hit(score, mask=None):
        mask = np.ones(len(score), bool) if mask is None else mask
        nz = mask & (score != 0)
        return float(np.mean((score[nz] > 0) == up[nz])), float(nz.mean())

    print("1. one-feature rules vs the network (validation, all rows):")
    rules = {"sign(imbalance)": F["X"][va, col["imbalance"]], "sign(ofi_1q)": F["X"][va, col["ofi_1q"]],
             "sign(ofi_10q)": F["X"][va, col["ofi_10q"]], "sign(ret_100ms) (momentum)": F["X"][va, col["ret_100ms"]],
             "NN10": s_nn}
    for name, s in rules.items():
        h, cov = hit(s)
        print(f"   {name:28s} hit {h:.3f} on {cov:.0%} of rows")

    print("\n2. time until the next mid change (validation rows):")
    bins = [0, 0.001, 1, 10, 100, 1000, np.inf]
    labels = ["<1us", "1us-1ms", "1-10ms", "10-100ms", "0.1-1s", ">1s"]
    b = pd.cut(gap_ms, bins, labels=labels, right=False)
    conf = np.abs(s_nn) > np.quantile(np.abs(s_nn), 0.9)
    rows = []
    for lab in labels:
        sel = np.asarray(b == lab)
        rows.append({"gap": lab, "share": sel.mean(), "NN10 hit": hit(s_nn, sel)[0],
                     "NN10 hit, top 10% conf": hit(s_nn, sel & conf)[0],
                     "imbalance hit": hit(rules["sign(imbalance)"], sel)[0]})
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"   median gap {np.median(gap_ms):.2f} ms, share under 1 ms {np.mean(gap_ms < 1):.3f}")

    print("\n3. size of the next move:")
    for size in (0.5, 1.0):
        sel = np.isclose(step, size)
        print(f"   {size} tick: share {sel.mean():.3f}, NN10 hit {hit(s_nn, sel)[0]:.3f}")
    sel = step > 1.0
    print(f"   >1 tick:  share {sel.mean():.3f}, NN10 hit {hit(s_nn, sel)[0]:.3f}")
    print("\n   spread now vs NN10 hit:")
    sp = F["X"][va, col["spread"]]
    for s_ in (1, 2, 3):
        sel = np.isclose(sp, s_) if s_ < 3 else sp >= 3
        print(f"   spread {'>=' if s_ == 3 else '=='}{s_}: share {sel.mean():.3f}, NN10 hit {hit(s_nn, sel)[0]:.3f}")


if __name__ == "__main__":
    main()
