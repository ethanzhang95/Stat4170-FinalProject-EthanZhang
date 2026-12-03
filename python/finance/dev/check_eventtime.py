"""Checks for the event-time cells (validation block only; the test block is never touched here).

    .venv/bin/python dev/check_eventtime.py

1. decision_schedule's closed form equals the plain one-at-a-time recurrence.
2. background_source equals a slow direct simulation of the worker, and never uses a snapshot from
   the future (causality).
3. signal_lifetime on the validation block reproduces the plan's numbers (25% of next moves within
   75 us, median wait 61 ms), as a sanity check of the label times.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from checks import CELLS, load_engine  # noqa: E402


def slow_schedule(t, d_in, s):
    start, finish, prev = [], [], -10**18
    for ti in t:
        st = max(ti + d_in, prev)
        start.append(st)
        prev = st + s
        finish.append(prev)
    return np.array(start), np.array(finish)


def slow_background(pub, model_us):
    """Step through time one microsecond event at a time."""
    n, src = len(pub), []
    free, used, done = 0, -1, []
    for i in range(n):
        read = pub[i]
        while used + 1 < n and max(free, pub[used + 1]) <= read:
            begin = max(free, pub[used + 1])
            newest = max(j for j in range(n) if pub[j] <= begin)
            used, free = newest, begin + model_us
            done.append((free, newest))
        ok = [sn for (ft, sn) in done if ft <= read]
        src.append(ok[-1] if ok else -1)
    return np.array(src)


def main():
    g = load_engine(*CELLS, "eventtime", "lifetime")
    rng = np.random.default_rng(4170)
    for trial in range(200):
        t = np.sort(rng.integers(0, 2_000, rng.integers(1, 60))).astype(np.int64)
        d_in, s = int(rng.integers(0, 50)), int(rng.integers(0, 40))
        a, b = g["decision_schedule"](t, d_in, s)
        c, d = slow_schedule(t, d_in, s)
        assert (a == c).all() and (b == d).all(), trial
        m = int(rng.integers(1, 120))
        src, _ = g["background_source"](a, 3, m)
        assert (src == slow_background(a + 3, m)).all(), trial
        assert (src < np.arange(len(t))).sum() + (src == np.arange(len(t))).sum() == len(t), "no future snapshots"
    print("schedule and background worker: 200 random cases match the direct simulation, all causal")

    tape = g["load_tape"](g["TAPE_PATH"])
    ev = g["to_events"](tape)
    t = ev["t"]
    F = g["build_features"](ev, g["file_hash"](g["TAPE_PATH"]))
    m = g["split_masks"](t, F, "next_move")
    va = np.flatnonzero(m["val"])
    gap = F["end_next_move"][va] - t[va]
    print(f"validation: {len(va):,} labelled events, wait to next move p25 {np.quantile(gap, .25):.0f} us, "
          f"median {np.median(gap) / 1000:.1f} ms")
    raw = np.zeros(len(va))                       # placeholder signal: lifetime share does not depend on it
    print(g["signal_lifetime"](F, t, va, [0, 75, 1_000, 61_000], raw, 1.0)[["reaction_us", "share_actionable"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
