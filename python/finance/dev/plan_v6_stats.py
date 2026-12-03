"""Numbers and figures quoted in ProjectPlan_v6 (validation block only; the test block is not scored).
Writes logs/plan_v6_stats.json, logs/fig_signal_lifetime.png, logs/fig_val_latency_sweep.png.
Run after dev/round2.py and dev/verify.py (it reads their caches and logs/verify.log).
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from checks import CELLS, load_engine  # noqa: E402

GREEN, BLUE, AMBER, INK, MUTED = "#2E7D4F", "#2563B0", "#B7791F", "#1F2933", "#52606D"


def main():
    g = load_engine(*CELLS)
    np, pd, plt = g["np"], g["pd"], g["plt"]
    CFG = g["CFG"]
    tape = g["load_tape"](g["TAPE_PATH"])
    ev = g["to_events"](tape)
    t = ev["t"]
    tape_key = g["file_hash"](g["TAPE_PATH"])
    F = g["build_features"](ev, tape_key)
    col = {n: j for j, n in enumerate(g["FEATURES"])}
    S = {}

    sess = (t >= g["OPEN_US"]) & (t < g["CLOSE_US"])
    S["events_total"] = int(len(t))
    S["quotes_total"] = int((ev["kind"] == 0).sum())
    S["trades_total"] = int((ev["kind"] == 1).sum())
    S["events_session"] = int(sess.sum())
    mc = (F["mid_t"] >= g["OPEN_US"]) & (F["mid_t"] < g["CLOSE_US"])
    S["mid_changes_session"] = int(mc.sum())
    S["mid_changes_per_s"] = float(mc.sum() / ((g["CLOSE_US"] - g["OPEN_US"]) / 1e6))
    tr = ev["kind"] == 1
    p = tape["p1"][tr] * 100
    S["subpenny_trade_share"] = float(np.mean(np.abs(p - np.round(p)) > 1e-6))
    masks = {n: g["split_masks"](t, F, n) for n in CFG["targets"]}
    for n, m in masks.items():
        S[f"rows_{n}"] = {k: int(m[k].sum()) for k in ("train", "val", "test")}
    b1, b2 = masks["next_move"]["bounds_us"]
    S["bounds_h"] = [b1 / 3.6e9, b2 / 3.6e9]
    for blk in ("train", "val", "test"):
        S[f"events_{blk}"] = int(len(g["block_rows"](t, F, blk)))

    m = masks["next_move"]
    va = np.flatnonzero(m["val"])
    up = F["y_next_move"][va] > 0.5
    gap_ms = (F["end_next_move"][va] - t[va]) / 1000
    S["gap_ms_quantiles"] = {q: float(np.quantile(gap_ms, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)}
    S["share_up_val"] = float(up.mean())
    sp = F["X"][va, col["spread"]]
    S["spread_share_val"] = {"1": float(np.isclose(sp, 1).mean()), "2": float(np.isclose(sp, 2).mean()),
                             ">=3": float((sp >= 3).mean())}

    key = g["key_of"](g["data_key"](tape_key), "next_move")
    prep = g["nn_prep"](F, t)
    net = g["train_nn"](prep, F["y_next_move"], m, "clf", CFG["nn"]["windows"]["NN10"], key)
    s_nn = g["nn_score"](net, prep, va)
    b = g["fit_trees"](F["X"], F["y_next_move"], m, key, {"learning_rate": 0.1, "min_data_in_leaf": 500}, "clf")
    s_w1 = g["tree_score"]({"booster": b, "k": 32, "kind": "clf"}, F["X"][va])
    s_imb = F["X"][va, col["imbalance"]]

    def hit(s, sel):
        nz = sel & (s != 0)
        return float(np.mean((s[nz] > 0) == up[nz]))

    edges = [0, 1, 10, 100, 1000, np.inf]
    labels = ["< 1 ms", "1-10 ms", "10-100 ms", "0.1-1 s", "> 1 s"]
    rows = []
    for lo, hi, lab in zip(edges[:-1], edges[1:], labels):
        sel = (gap_ms >= lo) & (gap_ms < hi)
        rows.append({"gap": lab, "share": float(sel.mean()), "NN10": hit(s_nn, sel), "W1": hit(s_w1, sel),
                     "imbalance rule": hit(s_imb, sel)})
    S["hit_by_gap"] = rows
    allrows = np.ones(len(va), bool)
    S["hit_all"] = {"NN10": hit(s_nn, allrows), "W1": hit(s_w1, allrows), "imbalance rule": hit(s_imb, allrows)}

    # ---- figure: signal lifetime
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6), dpi=200, gridspec_kw={"width_ratios": [1, 1.25]})
    x = np.arange(len(rows))
    a1.bar(x, [r["share"] * 100 for r in rows], color="#9AA5B1", width=0.7)
    for xi, r in zip(x, rows):
        a1.text(xi, r["share"] * 100 + 1, f"{r['share']:.0%}", ha="center", va="bottom", fontsize=9, color=INK)
    a1.set_xticks(x, labels, fontsize=8.5)
    a1.set_ylabel("share of validation events (%)")
    a1.set_title("Time until the next mid change", fontsize=10.5, color=INK)
    a1.set_ylim(0, 42)
    a1.grid(axis="y", alpha=0.25)
    for name, color, mk in (("NN10", GREEN, "o"), ("W1", BLUE, "s"), ("imbalance rule", AMBER, "^")):
        ys = [r[name] * 100 for r in rows]
        a2.plot(x, ys, color=color, lw=2, marker=mk, ms=7, label=name)
        dy = {"NN10": 1.3, "W1": 1.3, "imbalance rule": -2.6}[name]
        a2.text(x[1], ys[1] + dy, name, color=INK, fontsize=8.5, ha="center", va="bottom")
    a2.axhline(50, color=MUTED, lw=1, ls=":")
    a2.set_ylim(48, 85)
    a2.text(0, 51, "coin flip", color=MUTED, fontsize=8)
    a2.set_xticks(x, labels, fontsize=8.5)
    a2.set_xlim(-0.3, len(rows) - 0.7)
    a2.set_ylabel("next move called correctly (%)")
    a2.set_title("Accuracy by time until that move", fontsize=10.5, color=INK)
    a2.legend(frameon=False, fontsize=8.5, loc="upper right")
    a2.grid(axis="y", alpha=0.25)
    fig.suptitle("Validation block (12:45-14:22:30): the predictable part of the signal lives within ~100 ms",
                 fontsize=10.5, color=INK, y=1.02)
    fig.tight_layout()
    out = g["CACHE"].parent / "logs"
    fig.savefig(out / "fig_signal_lifetime.png", bbox_inches="tight", facecolor="white")

    # ---- figure: validation latency sweep, parsed from verify.log section E
    txt = (out / "verify.log").read_text()
    sec = txt[txt.index("E. fine latency sweep"):txt.index("F. bootstrap")]
    lines = [ln for ln in sec.splitlines() if re.match(r"\s+\d", ln)]
    E = pd.DataFrame([list(map(float, ln.split())) for ln in lines],
                     columns=["latency_ms", "B0_net", "B0_fills", "NN10_net", "NN10_fills", "diff", "ci_lo", "ci_hi"])
    S["val_latency_sweep"] = E.to_dict("records")
    fig, ax = plt.subplots(figsize=(10, 3.6), dpi=200)
    xi = np.arange(len(E))
    ax.axhline(0, color=MUTED, lw=1)
    ax.vlines(xi, E["ci_lo"], E["ci_hi"], color=GREEN, lw=2, alpha=0.5)
    ax.plot(xi, E["diff"], color=GREEN, marker="o", ms=7, lw=0)
    ax.plot(xi, E["B0_net"], color=MUTED, marker="s", ms=6, lw=1.2, ls="--", label="B0 net P&L on its own")
    for x_, d in zip(xi, E["diff"]):
        ax.text(x_ + 0.1, d - 0.12, f"{d:+.2f}", fontsize=8, color=INK, va="center")
    ax.set_xticks(xi, [f"{v:g}" for v in E["latency_ms"]])
    ax.set_xlabel("one-way latency (ms)")
    ax.set_ylabel("dollars over the block")
    ax.plot([], [], color=GREEN, marker="o", lw=2, alpha=0.8, label="NN10 shift minus B0, with 95% block-bootstrap CI")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.set_title("Validation block, exploratory: the only significant gain is at 0.1 ms, and B0 itself moves by "
                 "about $1.6 with latency", fontsize=10.5, color=INK)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "fig_val_latency_sweep.png", bbox_inches="tight", facecolor="white")

    (out / "plan_v6_stats.json").write_text(json.dumps(S, indent=1))
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
