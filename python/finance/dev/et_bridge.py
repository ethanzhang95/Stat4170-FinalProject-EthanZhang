"""B0 bridge table on the validation block (plan v7 6.4): the CS3 broker, then the event-time engine
with one v7 realism rule switched on at a time. B0 (no model), 1 ms one-way latency, zero service time.
The test block is not touched.

    .venv/bin/python dev/et_bridge.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from checks import CELLS, load_engine  # noqa: E402

g = load_engine(*CELLS, "exchange")


def main():
    tape = g["load_tape"](g["TAPE_PATH"])
    X = g["et_arrays"](tape)
    b1, b2 = (g["OPEN_US"] + int(s * (g["CLOSE_US"] - g["OPEN_US"])) for s in g["CFG"]["split"])
    t0, t1 = b1 / 1e6, b2 / 1e6
    print(f"validation block {t0 / 3600:.4f}h to {t1 / 3600:.4f}h")

    rows = []
    t = time.time()
    cs3 = g["window_pnl"](g["slice_tape"](tape, t0, t1), None, 1.0)
    rows.append(("CS3 QueueBroker (current engine)", cs3["net"], cs3["fills"], "", "", "", "", time.time() - t))

    steps = [("event-time engine, CS3 rules", dict(ids=False, post_only=False, cross_fill=False, tape_first=False)),
             ("+ tape before our orders", dict(ids=False, post_only=False, cross_fill=False, tape_first=True)),
             ("+ cancel then new, order IDs", dict(ids=True, post_only=False, cross_fill=False, tape_first=True)),
             ("+ post-only", dict(ids=True, post_only=True, cross_fill=False, tape_first=True)),
             ("+ crossing quote fills (all v7 rules)", dict(ids=True, post_only=True, cross_fill=True, tape_first=True))]
    for name, kw in steps:
        t = time.time()
        res = g["run_et"](tape, X, t0, t1, latency_ms=1.0, **kw)
        s = g["et_summary"](res)
        rows.append((name, s["net"], s["fills"], s["orders"], s["rejects"], s["too_late"], s["cross_fills"],
                     time.time() - t))
        last = s
    print(f"\n{'step':42s} {'net $':>8s} {'fills':>6s} {'orders':>7s} {'rejects':>7s} {'late cxl':>8s} "
          f"{'cross':>6s} {'secs':>5s}")
    for r in rows:
        print(f"{r[0]:42s} {r[1]:8.2f} {r[2]:6d} {r[3]!s:>7s} {r[4]!s:>7s} {r[5]!s:>8s} {r[6]!s:>6s} {r[7]:5.1f}")
    f = last["fills"]
    print(f"\nall v7 rules: {last['cross_fills']} of {f} fills ({last['cross_fills'] / max(f, 1):.1%}) came from a quote "
          f"crossing a resting order, {last['through_fills']} from trade-throughs, {last['queue_fills']} from the queue. "
          f"max |inventory| {last['max_abs_inv']}, at most {last['max_older']} replaced orders in flight per side pair")


if __name__ == "__main__":
    main()
