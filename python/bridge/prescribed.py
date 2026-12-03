"""Python reference for the C++ hot path's decisions.

The C++ hot path makes one decision per stream message (tape event or prescribed fill). To get the
exact decisions to compare against, we drive the real `quote_tick` (engine.py, unchanged) with a
broker that replays a slice of the tape, never fills our orders from the tape, and instead delivers
each prescribed fill as its own poll right after the trade that triggered it. One `quote_tick` call
then handles exactly one stream message, like the C++ code.

What we record per message comes from quote_tick's own state after the call (the working prices,
the inventory) and from wrapping the broker's send and cancel calls, so the strategy logic is not
re-implemented here.
"""
import numpy as np

import formats as fm

MODEL_IDS = {"W0": 0, "logistic": 1, "W1": 2, "W2": 3, "W3": 4}


def index_slice(tape, i0, i1):
    """The parsed tape restricted to events i0 .. i1-1, rebuilt the way load_tape builds it."""
    sub = {k: tape[k][i0:i1] for k in ("kind", "t", "p1", "p2", "s1", "s2", "dark", "good")}
    sub["day"] = tape["day"]
    quote = sub["kind"] == 0
    valid = quote & (sub["p2"] > sub["p1"])
    sub["mid_t"], sub["mid"] = sub["t"][valid], 0.5 * (sub["p1"][valid] + sub["p2"][valid])
    sub["quote_t"], sub["bid"], sub["ask"] = sub["t"][quote], sub["p1"][quote], sub["p2"][quote]
    return sub


def make_broker_class(g):
    ReplayBroker, OrderFilled = g["ReplayBroker"], g["OrderFilled"]

    class PrescribedBroker(ReplayBroker):
        """Replays a tape slice. Our orders never fill from the tape. fills_after maps a local tape
        index to the fills [(side, price, size), ...] delivered, one poll each, right after it."""

        def __init__(self, tape, fills_after):
            super().__init__(tape, good_only=True)
            self._fills_after = fills_after
            self._queued = []
            self.last_tape_index = -1
            self.sent = {"buy": False, "sell": False}
            self.cancelled = {"buy": False, "sell": False}

        def send_limit_order(self, side, price, size):
            self.sent[side] = True
            super().send_limit_order(side, price, size)

        def cancel_order(self, side):
            self.cancelled[side] = True
            super().cancel_order(side)

        def poll(self):
            self.sent = {"buy": False, "sell": False}
            self.cancelled = {"buy": False, "sell": False}
            if self._queued:
                side, price, size = self._queued.pop(0)
                messages = self._pending_broker_messages     # order acks, ignored by quote_tick
                self._pending_broker_messages = []
                messages.append(OrderFilled(-1, side, price, size))
                return messages
            messages = super().poll()
            if not self.done:
                self.last_tape_index = self._i - 1
                self._queued = list(self._fills_after.get(self.last_tape_index, ()))
            return messages

        def _check_fill(self, trade):
            return []

    return PrescribedBroker


def shift_ticks_from(raw, has_mid, cutoff):
    """-1 / 0 / +1 per event: the one-tick shift the model holds after that event."""
    s = np.where(np.abs(raw) > cutoff, np.sign(raw), 0.0).astype(np.int8)
    s[~has_mid] = 0
    return s


def reference_decisions(g, tape, i0, i1, fills_after, shift_ticks=None, has_mid=None):
    """Decisions for every stream message of tape events i0 .. i1-1 (prescribed fills included),
    starting flat with no working orders. fills_after uses local indices (0 = event i0).
    shift_ticks and has_mid are per local event; None means W0 (no model)."""
    sub = index_slice(tape, i0, i1)
    broker = make_broker_class(g)(sub, fills_after)
    book = g["new_book"]()
    n_fills = sum(len(v) for v in fills_after.values())
    n = (i1 - i0) + n_fills
    TICK = g["TICK"]
    cfg = {} if shift_ticks is None else {"shift": lambda b: float(shift_ticks[b.last_tape_index]) * TICK}
    out = np.zeros(n, dtype=fm.DECISION_DTYPE)
    px = lambda p: 0 if p is None else int(round(p * 1_000_000))
    for k in range(n):
        g["quote_tick"](broker, book, cfg)
        assert not broker.done
        j = broker.last_tape_index
        w = book["working"]
        flags = ((fm.DEC_BID_ON if w["buy"] is not None else 0) | (fm.DEC_ASK_ON if w["sell"] is not None else 0)
                 | (fm.DEC_BID_SENT if broker.sent["buy"] else 0) | (fm.DEC_ASK_SENT if broker.sent["sell"] else 0)
                 | (fm.DEC_BID_CXL if broker.cancelled["buy"] else 0) | (fm.DEC_ASK_CXL if broker.cancelled["sell"] else 0))
        if shift_ticks is None or not has_mid[j]:
            shift, pred = 0, fm.NO_PRED
        else:
            shift, pred = int(shift_ticks[j]), np.uint64(i0 + j)
        out[k] = (px(w["buy"]), px(w["sell"]), pred, book["inventory"], shift, flags)
    assert broker._i == i1 - i0 and not broker._queued, "every event and fill consumed"
    return out


def fills_by_trade(tape, fills, i0=0, i1=None):
    """Map B0's fill log onto the trade events that caused them: {local index: [(side, price, size)]}.
    Also returns global seq, price ($1e-6) and signed size arrays for building stream.bin."""
    t = tape["t"]
    i1 = len(t) if i1 is None else i1
    idx = np.searchsorted(t, fills["t"].values)
    assert (t[idx] == fills["t"].values).all(), "every fill time is a tape event time"
    assert (tape["kind"][idx] == 1).all(), "every fill comes from a trade"
    sides, prices, sizes = fills["side"].values, fills["price"].values, fills["size"].values
    out = {}
    for i, sd, p, sz in zip(idx, sides, prices, sizes):
        if i0 <= i < i1:
            out.setdefault(int(i - i0), []).append((sd, float(p), int(sz)))
    signed = np.where(sides == "buy", sizes, -sizes).astype(np.int64)
    px = np.round(prices * 1_000_000).astype(np.int64)
    return out, idx.astype(np.int64), px, signed
