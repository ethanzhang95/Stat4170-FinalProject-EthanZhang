"""Checks for the exchange cell (plan v7 2.1 and 6.2). Synthetic data only, nothing from the test block.

    .venv/bin/python dev/check_exchange.py

1. Hand cases: one per matcher rule.
2. The same-microsecond order: tape before our order (v7), and CS3's order (ours first) when asked.
3. Random synthetic tapes, W0 strategy with order IDs: the fast event loop gives exactly the same
   ledger as a slow, separately written scheduler, and the ledger obeys the exchange's invariants.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from checks import CELLS, load_engine  # noqa: E402

g = load_engine(*CELLS, "exchange")
Matcher, EventTimeBroker = g["Matcher"], g["EventTimeBroker"]
NEW_IN, CXL_IN, ACK, REJECT, CXL_DONE, CXL_NOTLIVE, FILL = (g[k] for k in
                                                            ("NEW_IN", "CXL_IN", "ACK", "REJECT", "CXL_DONE", "CXL_NOTLIVE", "FILL"))
BY_QUEUE, BY_THROUGH, BY_CROSS = g["BY_QUEUE"], g["BY_THROUGH"], g["BY_CROSS"]
C = 10_000                                   # one cent in $1e-6


def arrays(events):
    """events: list of ("q", bid_cents, ask_cents, bid_shares, ask_shares) or ("t", px_cents, shares, lit_good)."""
    n = len(events)
    X = {k: np.zeros(n, dtype=np.int64) for k in ("p1", "p2", "s1", "s2")}
    X["kind"], X["lit_good"] = np.zeros(n, dtype=np.int8), np.zeros(n, dtype=bool)
    for i, e in enumerate(events):
        if e[0] == "q":
            X["p1"][i], X["p2"][i], X["s1"][i], X["s2"][i] = e[1] * C, e[2] * C, e[3], e[4]
        else:
            X["kind"][i], X["p1"][i], X["s1"][i], X["lit_good"][i] = 1, e[1] * C, e[2], e[3]
    return X


class Rec:
    def __init__(self):
        self.rows = []

    def __call__(self, ex, kind, cl, side, px, qty, i, reason):
        self.rows.append((kind, cl, side, qty, reason))

    def kinds(self, kind):
        return [r for r in self.rows if r[0] == kind]


def matcher(events, **kw):
    rec = Rec()
    return Matcher(arrays(events), rec, **kw), rec


def hand_cases():
    # queue depletion: 3 shares ahead, prints of 2, 1, 1 at our price
    m, r = matcher([("q", 100, 101, 3, 5), ("t", 100, 2, True), ("t", 100, 1, True), ("t", 100, 1, True)])
    m.on_tape(0, 0)
    m.on_new(1, "buy", 100 * C, 1, 1)
    assert m.live["buy"][3] == 3
    m.on_tape(1, 2)
    assert not r.kinds(FILL) and m.live["buy"][3] == 1
    m.on_tape(2, 3)
    assert not r.kinds(FILL) and m.live["buy"][3] == 0
    m.on_tape(3, 4)
    assert r.kinds(FILL) == [(FILL, 1, "buy", 1, BY_QUEUE)]

    # one print bigger than the queue fills us at once, sell side
    m, r = matcher([("q", 100, 101, 5, 3), ("t", 101, 4, True)])
    m.on_tape(0, 0)
    m.on_new(1, "sell", 101 * C, 1, 1)
    m.on_tape(1, 2)
    assert r.kinds(FILL) == [(FILL, 1, "sell", 1, BY_QUEUE)]

    # a print through our price fills us whatever is ahead
    m, r = matcher([("q", 100, 101, 50, 5), ("t", 99, 1, True)])
    m.on_tape(0, 0)
    m.on_new(1, "buy", 100 * C, 1, 1)
    m.on_tape(1, 2)
    assert r.kinds(FILL) == [(FILL, 1, "buy", 1, BY_THROUGH)]

    # behind the touch: the touch's size is ahead of us. Inside the spread: nobody is
    m, r = matcher([("q", 100, 103, 40, 5)])
    m.on_tape(0, 0)
    m.on_new(1, "buy", 99 * C, 1, 1)
    m.on_new(2, "sell", 102 * C, 1, 1)
    assert m.live["buy"][3] == 40 and m.live["sell"][3] == 0

    # when the touch moves onto our price, the shares ahead are capped at the new displayed size
    m, r = matcher([("q", 100, 101, 50, 5), ("q", 99, 100, 10, 5)])
    m.on_tape(0, 0)
    m.on_new(1, "buy", 99 * C, 1, 1)
    assert m.live["buy"][3] == 50
    m.on_tape(1, 2)
    assert m.live["buy"][3] == 10

    # a quote crossing a resting order fills it at its own price (locked counts), both sides
    m, r = matcher([("q", 100, 102, 5, 5), ("q", 99, 100, 5, 5), ("q", 101, 103, 5, 5), ("q", 102, 104, 5, 5)])
    m.on_tape(0, 0)
    m.on_new(1, "buy", 100 * C, 1, 1)
    m.on_new(2, "sell", 102 * C, 1, 1)
    m.on_tape(1, 2)
    assert r.kinds(FILL) == [(FILL, 1, "buy", 1, BY_CROSS)] and m.live["sell"] is not None
    m.on_tape(2, 3)
    assert len(r.kinds(FILL)) == 1                          # bid 101 < our ask 102: not crossed yet
    m.on_tape(3, 4)
    assert r.kinds(FILL)[1] == (FILL, 2, "sell", 1, BY_CROSS)
    m, r = matcher([("q", 100, 102, 5, 5), ("q", 99, 100, 5, 5)], cross_fill=False)
    m.on_tape(0, 0)
    m.on_new(1, "buy", 100 * C, 1, 1)
    m.on_tape(1, 2)
    assert not r.kinds(FILL)                                # CS3's rule: wait for a print

    # off-exchange or ineligible prints never fill or move the queue
    m, r = matcher([("q", 100, 101, 3, 5), ("t", 100, 10, False), ("t", 99, 10, False)])
    m.on_tape(0, 0)
    m.on_new(1, "buy", 100 * C, 1, 1)
    m.on_tape(1, 2)
    m.on_tape(2, 3)
    assert not r.kinds(FILL) and m.live["buy"][3] == 3

    # post-only: an order that would cross or lock on arrival is rejected, also against a locked quote
    m, r = matcher([("q", 100, 101, 5, 5), ("q", 100, 100, 5, 5)])
    m.on_tape(0, 0)
    m.on_new(1, "buy", 101 * C, 1, 1)
    m.on_new(2, "sell", 100 * C, 1, 1)
    assert [x[1] for x in r.kinds(REJECT)] == [1, 2] and m.live == {"buy": None, "sell": None}
    m.on_tape(1, 2)
    m.on_new(3, "buy", 100 * C, 1, 3)
    assert r.kinds(REJECT)[-1][1] == 3
    m, r = matcher([("q", 100, 101, 5, 5)], post_only=False)
    m.on_tape(0, 0)
    m.on_new(1, "buy", 101 * C, 1, 1)
    assert not r.kinds(REJECT) and r.kinds(ACK)

    # cancels: before a fill it works, after a fill it is too late, for a rejected order it is not live
    m, r = matcher([("q", 100, 101, 0, 5), ("t", 100, 1, True)])
    m.on_tape(0, 0)
    m.on_new(1, "buy", 100 * C, 1, 1)
    m.on_cancel(1, "buy", 2)
    m.on_tape(1, 3)
    assert r.kinds(CXL_DONE) and not r.kinds(FILL)
    m, r = matcher([("q", 100, 101, 0, 5), ("t", 100, 1, True)])
    m.on_tape(0, 0)
    m.on_new(1, "buy", 100 * C, 1, 1)
    m.on_tape(1, 2)
    m.on_cancel(1, "buy", 3)
    assert r.kinds(FILL) and r.kinds(CXL_NOTLIVE)
    m, r = matcher([("q", 100, 101, 5, 5)])
    m.on_tape(0, 0)
    m.on_new(1, "buy", 101 * C, 1, 1)
    m.on_cancel(1, "buy", 2)
    assert r.kinds(REJECT) and r.kinds(CXL_NOTLIVE)

    # a second live order on one side is a strategy bug
    m, r = matcher([("q", 100, 101, 5, 5)])
    m.on_tape(0, 0)
    m.on_new(1, "buy", 99 * C, 1, 1)
    try:
        m.on_new(2, "buy", 98 * C, 1, 2)
        raise SystemExit("expected an assertion")
    except AssertionError:
        pass
    m.on_new(3, "buy", 98 * C, 1, 3, replace=True)          # CS3's replace call is allowed
    assert m.live["buy"][0] == 3
    print("hand cases: queue, trade-through, behind and inside the touch, size cap, crossing quote, "
          "off-exchange and ineligible prints, post-only, cancels, one order per side: all pass")


def synthetic_tape(rng, n):
    """A random tape in the format load_tape returns: whole-cent quotes, some locked or crossed, sizes in
    shares x 100, trades at, inside and through the touch, some off-exchange or ineligible."""
    t = 34_200.0 + 10.0 + np.cumsum(rng.integers(1, 3_000, n)) / 1e6   # distinct microseconds after 9:30
    kind = (rng.random(n) < 0.35).astype(np.int8)
    p1, p2, s1, s2 = (np.zeros(n) for _ in range(4))
    dark, good = np.zeros(n, dtype=bool), np.ones(n, dtype=bool)
    bid = 77_000
    for i in range(n):
        if kind[i] == 0 or i == 0:
            kind[i] = 0
            bid += int(rng.choice([-1, 0, 0, 0, 1]))
            spread = int(rng.choice([1, 1, 2, 3, 0, -1], p=[.4, .2, .2, .1, .07, .03]))
            p1[i], p2[i] = bid / 100, (bid + spread) / 100
            s1[i], s2[i] = 100 * rng.integers(1, 8), 100 * rng.integers(1, 8)
        else:
            p1[i] = (bid + int(rng.choice([-1, 0, 0, 1, 2]))) / 100
            p2[i] = np.nan
            s1[i] = float(rng.integers(1, 6))
            dark[i], good[i] = rng.random() < 0.2, rng.random() > 0.1
    return {"kind": kind, "t": t, "p1": p1, "p2": p2, "s1": s1, "s2": s2, "dark": dark, "good": good}


class SlowBroker(EventTimeBroker):
    """The same semantics with a different scheduler: every pending step sits in one plain list, tape
    and market events included from the start, and the smallest (time, priority, creation) is taken
    each time by a full scan."""

    def run(self, step, book, cfg):
        from collections import deque
        pend, made = [], [0]

        def add(t, prio, item):
            pend.append((t, prio, made[0], item))
            made[0] += 1

        for i in range(self.i0, self.i1):
            t = int(self.X["t_us"][i]) * 1000
            add(t, self.p_tape, ("tape", i))
            add(t + self.d_in, 3, ("market", i))
        self._push = lambda t, prio, item: add(t, prio, item)          # exchange reports land in the list
        queue, state = deque(), {"busy": False}

        def start(now):
            inp = queue.popleft()
            if inp[0] == "market":
                i = inp[1]
                self.last_event = i
                tp = self.tape
                msg = (g["QuoteUpdate"](float(tp["t"][i]), float(tp["p1"][i]), float(tp["p2"][i])) if tp["kind"][i] == 0
                       else g["TradePrint"](float(tp["t"][i]), float(tp["p1"][i]), int(tp["s1"][i])))
            else:
                msg = inp[1]
            self._msgs, self._out = [msg], []
            step(self, book, cfg)
            self.decisions += 1
            finish = now + self.service
            for prio, what, arg in self._out:
                add(finish + self.d_out, prio, (what, arg))
            add(finish, 5, ("done", None))

        while pend:
            e = min(pend)
            pend.remove(e)
            now, _, _, (what, arg) = e
            if what == "tape":
                self.matcher.on_tape(arg, now)
            elif what in ("market", "report"):
                queue.append((what, arg))
                if not state["busy"]:
                    state["busy"] = True
                    start(now)
            elif what == "done":
                state["busy"] = False
                if queue:
                    state["busy"] = True
                    start(now)
            elif what in ("new", "new_replace"):
                o = self.orders[arg]
                self.matcher.on_new(arg, o["side"], o["px"], o["size"], now, replace=what == "new_replace")
            elif what == "cxl":
                self.matcher.on_cancel(arg, self.orders[arg]["side"], now)
            else:
                self.matcher.on_cancel(0, arg, now, by_side=True)
        return self


def run_both(tape, X, d_in, d_out, service, **rules):
    out = []
    for cls in (EventTimeBroker, SlowBroker):
        b = cls(tape, X, 0, len(tape["t"]), d_in, d_out, service, **rules)
        book = g["new_book"]()
        b.run(g["quote_tick_et"], book, {})
        out.append((b, book))
    return out


def ledger_invariants(b, book):
    acked, done, filled = set(), set(), {}
    last = -1
    for ex, kind, cl, side, px, qty, i, reason in b.ledger:
        assert ex >= last, "exchange time never goes backwards"
        last = ex
        if kind == NEW_IN:
            o = b.orders[cl]
            assert ex == o["sent_ns"] + b.d_out, "an order arrives exactly d_out after its decision"
        elif kind == ACK:
            acked.add(cl)
        elif kind == FILL:
            assert cl in acked and cl not in done and cl not in filled, "fill only of a live, accepted order"
            filled[cl] = qty
            assert qty == b.orders[cl]["size"]
        elif kind == CXL_DONE:
            assert cl in acked and cl not in filled
            done.add(cl)
    sign = {"buy": 1, "sell": -1}
    assert sum(sign[b.orders[c]["side"]] * q for c, q in filled.items()) == book["inventory"]


def random_tapes():
    rng = np.random.default_rng(4170)
    stats = {"orders": 0, "fills": 0, "rejects": 0, "too_late": 0, "cross": 0}
    for trial in range(60):
        tape = synthetic_tape(rng, int(rng.integers(50, 400)))
        X = g["et_arrays"](tape)
        d_in, d_out = int(rng.integers(0, 3)) * int(rng.integers(0, 2_000_000)), int(rng.integers(0, 2_000_000))
        service = int(rng.choice([0, 500, 50_000]))
        (fast, fbook), (slow, sbook) = run_both(tape, X, d_in, d_out, service)
        assert fast.ledger == slow.ledger, f"trial {trial}: schedulers disagree"
        assert fbook["inventory"] == sbook["inventory"] and fast.decisions == slow.decisions
        ledger_invariants(fast, fbook)
        kinds = [r[1] for r in fast.ledger]
        stats["orders"] += kinds.count(NEW_IN)
        stats["fills"] += kinds.count(FILL)
        stats["rejects"] += kinds.count(REJECT)
        stats["too_late"] += kinds.count(CXL_NOTLIVE)
        stats["cross"] += sum(1 for r in fast.ledger if r[1] == FILL and r[7] == BY_CROSS)
    print(f"random tapes: 60 tapes, fast and slow schedulers give identical ledgers, invariants hold. "
          f"Exercised {stats}")


def same_microsecond():
    """Quote at t, then a print through the bid 1 ms later. Our bid one cent behind the touch is decided
    on the quote and, with d_out = 1 ms, lands at exactly the print's time."""
    tape = {"kind": np.array([0, 1], dtype=np.int8), "t": np.array([36_000.0, 36_000.001]),
            "p1": np.array([770.00, 769.98]), "p2": np.array([770.02, np.nan]), "s1": np.array([500.0, 3.0]),
            "s2": np.array([500.0, 0.0]), "dark": np.array([False, False]), "good": np.array([True, True])}
    X = g["et_arrays"](tape)
    fills = {}
    for tape_first in (True, False):
        b = EventTimeBroker(tape, X, 0, 2, 0, 1_000_000, 0, tape_first=tape_first)
        b.run(g["quote_tick_et"], g["new_book"](), {})
        fills[tape_first] = [r for r in b.ledger if r[1] == FILL]
    assert not fills[True], "tape first: the print happens before our order exists"
    assert len(fills[False]) == 1, "CS3 order: our order lands first and the print fills it"
    print("same microsecond: tape-first leaves the order unfilled, CS3's order fills it")


if __name__ == "__main__":
    hand_cases()
    same_microsecond()
    random_tapes()
