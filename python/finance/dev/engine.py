# CELL: imports
from collections import deque
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

import main
from fake_broker import FakeBroker, OrderFilled, QuoteUpdate, TradePrint
from main import MAX_INVENTORY, ORDER_SIZE, QUOTE_OFFSET, INVENTORY_SKEW
from simulate_as import simulate_as

TAPE_PATH = "data/20260812_spy.txt"
SEED = 4170
HHMM = mdates.DateFormatter("%H:%M")

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
pd.set_option("display.width", 200)


# CELL: parse
OPEN_S, CLOSE_S = 9.5 * 3600, 16 * 3600   # 9:30 and 16:00, in seconds after midnight
TICK = 0.01
GOOD_CONDITIONS = {14, 37, 41}            # intermarket sweep, odd lot, trade-through exempt
SIZE_SCALE = 0.01                         # displayed sizes are shares x 100


def _field(line, key, start=0):
    i = line.index(key, start) + len(key)
    return line[i:line.index(",", i)], i


def load_tape(path):
    """Parse the tape once into arrays, one row per line, in file order."""
    kind, t, p1, p2, s1, s2, dark, good = ([] for _ in range(8))
    day = None
    with open(path) as f:
        for line in f:
            stamp, i = _field(line, "local_time=")
            day = day or stamp[:10]
            t.append(int(stamp[11:13]) * 3600 + int(stamp[14:16]) * 60 + float(stamp[17:]))
            if "bid=" in line:
                bid, i = _field(line, "bid=", i)
                ask, i = _field(line, "ask=", i)
                bid_size, i = _field(line, "bid_size=", i)
                ask_size, i = _field(line, "ask_size=", i)
                kind.append(0)
                p1.append(float(bid))
                p2.append(float(ask))
                s1.append(float(bid_size))   # float() also reads values written like "1e+05"
                s2.append(float(ask_size))
                dark.append(False)
                good.append(True)
            else:
                last, i = _field(line, "last=", i)
                size, i = _field(line, " size=", i)
                exchange, i = _field(line, "exchange=", i)
                j = line.index("conditions=[", i) + len("conditions=[")
                conditions = {int(c) for c in line[j:line.index("]", j)].split(",") if c.strip()}
                kind.append(1)
                p1.append(float(last))
                p2.append(np.nan)
                s1.append(float(size))
                s2.append(0.0)
                dark.append(exchange == "DARK")
                good.append(conditions <= GOOD_CONDITIONS and float(size) >= 1)
    tape = {"kind": np.array(kind, dtype=np.int8), "t": np.array(t), "p1": np.array(p1), "p2": np.array(p2),
            "s1": np.array(s1), "s2": np.array(s2), "dark": np.array(dark), "good": np.array(good),
            "day": datetime.strptime(day, "%Y-%m-%d")}
    quote = tape["kind"] == 0
    valid = quote & (tape["p2"] > tape["p1"])   # skip locked and crossed quotes
    tape["mid_t"], tape["mid"] = tape["t"][valid], 0.5 * (tape["p1"][valid] + tape["p2"][valid])
    tape["quote_t"], tape["bid"], tape["ask"] = tape["t"][quote], tape["p1"][quote], tape["p2"][quote]
    return tape


def mid_at(tape, times):
    """Last valid mid at or before each time."""
    i = np.searchsorted(tape["mid_t"], times, side="right") - 1
    return tape["mid"][np.clip(i, 0, None)]


def quote_at(tape, time):
    i = np.searchsorted(tape["quote_t"], time, side="right") - 1
    return tape["bid"][i], tape["ask"][i]


# CELL: broker
class ReplayBroker(FakeBroker):
    """FakeBroker that replays the parsed tape instead of re-reading the file.

    Same messages and the same fill rule as FakeBroker, plus a log of every order and fill.
    good_only=True means only prints that traded against the book can fill us.
    """

    def __init__(self, tape, good_only=True, as_is=False):
        self._tape, self._n, self._i = tape, len(tape["t"]), 0
        self._resting = {}
        self._next_order_id = 1
        self._pending_broker_messages = []
        self.done = False
        self.good_only = good_only
        self.as_is = as_is   # datetime stamps, so main.handle_next_tick can run unchanged
        self.now = tape["t"][0]
        self.bid = self.ask = self.bid_size = self.ask_size = self.mid = None
        self._dark = False
        self.fills = []    # (time, side, price, size, mid at the fill)
        self.orders = {}   # order_id -> [side, ticks behind the touch when placed, filled?]

    def send_limit_order(self, side, price, size):
        super().send_limit_order(side, price, size)
        if self.bid is None:
            behind = 0
        elif side == "buy":
            behind = round((self.bid - price) / TICK)
        else:
            behind = round((price - self.ask) / TICK)
        self.orders[self._next_order_id - 1] = [side, behind, False]
        self._on_new_order(side, behind)

    def poll(self):
        if self._i >= self._n:
            self.done = True
            return []
        tp, i = self._tape, self._i
        self._i += 1
        t = tp["t"][i]
        self._before_event(t)
        self.now = t
        stamp = tp["day"] + timedelta(seconds=t) if self.as_is else t
        messages = self._pending_broker_messages
        self._pending_broker_messages = []
        if tp["kind"][i] == 0:
            self.bid, self.ask = tp["p1"][i], tp["p2"][i]
            self.bid_size, self.ask_size = tp["s1"][i] * SIZE_SCALE, tp["s2"][i] * SIZE_SCALE
            if self.ask > self.bid:
                self.mid = 0.5 * (self.bid + self.ask)
            self._on_quote()
            messages.append(QuoteUpdate(stamp, self.bid, self.ask))
        else:
            trade = TradePrint(stamp, tp["p1"][i], int(tp["s1"][i]))
            messages.append(trade)
            if tp["good"][i] or not self.good_only:
                self._dark = tp["dark"][i]
                for f in self._check_fill(trade):
                    self.fills.append((t, f.side, f.price, f.size, self.mid))
                    self.orders[f.order_id][2] = True
                    messages.append(f)
        return self._deliver(t, messages)

    # hooks for the latency (Section 3) and queue (Section 4) brokers
    def _on_new_order(self, side, behind):
        pass

    def _before_event(self, t):
        pass

    def _on_quote(self):
        pass

    def _deliver(self, t, messages):
        return messages


# CELL: strategy
class _NoHistory(list):
    """main.handle_next_tick appends to this every tick. We rebuild PnL from the fill log instead."""

    def append(self, item):
        pass


def new_book():
    return {"time": None, "best_bid": None, "best_ask": None, "last_trade_price": None, "mid": None,
            "inventory": 0, "cash": 0.0, "pnl_history": _NoHistory(), "working": {"buy": None, "sell": None}}


def quote_tick(broker, book, cfg):
    """main.handle_next_tick, changed to re-send a quote only when its price changes and to never cross.

    cfg keys: offset (number, or a function of (book, time)), skew per share, gate (function that
    returns True to pull both quotes), clamp, shift (function of the broker returning dollars added to
    both quotes before rounding and the clamp; the final project's model signal).
    """
    for m in broker.poll():
        if isinstance(m, QuoteUpdate):
            book["time"] = m.time
            book["best_bid"], book["best_ask"] = m.bid, m.ask
            if m.ask > m.bid:
                book["mid"] = 0.5 * (m.bid + m.ask)
        elif isinstance(m, TradePrint):
            book["time"] = m.time
        elif isinstance(m, OrderFilled):
            sign = 1 if m.side == "buy" else -1
            book["inventory"] += sign * m.size
            book["cash"] -= sign * m.price * m.size
            book["working"][m.side] = None
    if book["mid"] is None:
        return
    t = book["time"]
    offset = cfg.get("offset", QUOTE_OFFSET)
    if callable(offset):
        offset = offset(book, t)
    gate = cfg.get("gate")
    inv = book["inventory"]
    if not OPEN_S <= t < CLOSE_S or (gate is not None and gate(book, t)):
        want = {"buy": None, "sell": None}
    else:
        skew = inv * cfg.get("skew", INVENTORY_SKEW)
        bid, ask = book["best_bid"], book["best_ask"]
        shift = cfg["shift"](broker) if "shift" in cfg else 0.0
        want_bid, want_ask = round(bid - offset - skew + shift, 2), round(ask + offset - skew + shift, 2)
        if cfg.get("clamp", True):   # stay passive, so every fill is a maker fill
            want_bid, want_ask = min(want_bid, round(ask - TICK, 2)), max(want_ask, round(bid + TICK, 2))
        want = {"buy": want_bid if inv < MAX_INVENTORY else None,
                "sell": want_ask if inv > -MAX_INVENTORY else None}
    for side, price in want.items():
        if price != book["working"][side]:
            if price is None:
                broker.cancel_order(side)
            else:
                broker.send_limit_order(side, price, ORDER_SIZE)
            book["working"][side] = price


def run(tape, cfg=None, broker_cls=ReplayBroker, as_is=False, **broker_kw):
    """One backtest over the full tape. as_is=True runs main.handle_next_tick on FakeBroker's rules."""
    broker = ReplayBroker(tape, good_only=False, as_is=True) if as_is else broker_cls(tape, **broker_kw)
    book = new_book()
    while not broker.done:
        if as_is:
            main.handle_next_tick(broker, book)
        else:
            quote_tick(broker, book, cfg or {})
    fills = pd.DataFrame(broker.fills, columns=["t", "side", "price", "size", "mid"])
    fills = fills[fills["size"] > 0].reset_index(drop=True)   # FakeBroker "fills" 0 shares on fractional prints
    fills["sign"] = np.where(fills["side"] == "buy", 1, -1)
    orders = pd.DataFrame.from_dict(broker.orders, orient="index", columns=["side", "behind", "filled"])
    return {"fills": fills, "orders": orders, "book": book, "cfg": cfg}


# CELL: accounting
GRID = np.arange(OPEN_S, CLOSE_S + 1, 1.0)   # one point per second, 9:30 to 16:00
RHO, TAKER_FEE = 0.0025, 0.0030


def pnl_path(tape, fills, rho=0.0, grid=GRID):
    """Mark-to-mid PnL (plus rebates earned so far) and inventory on the grid, rebuilt from the fill log."""
    i = np.searchsorted(fills["t"].values, grid, side="right")
    inv = np.concatenate([[0], np.cumsum(fills["sign"] * fills["size"])])[i]
    cash = np.concatenate([[0.0], np.cumsum(-fills["sign"] * fills["price"] * fills["size"])])[i]
    shares = np.concatenate([[0], np.cumsum(fills["size"])])[i]
    index = pd.to_datetime(tape["day"]) + pd.to_timedelta(grid, unit="s")
    return pd.DataFrame({"pnl": cash + inv * mid_at(tape, grid) + rho * shares, "inventory": inv}, index=index)


def drawdown(pnl):
    return pnl - pnl.cummax()


def settle(tape, fills, rho=RHO, taker_fee=TAKER_FEE):
    """Gross PnL with end-of-day inventory flattened by crossing the spread, then rebates and fees."""
    q = int((fills["sign"] * fills["size"]).sum())
    cash = float(-(fills["sign"] * fills["price"] * fills["size"]).sum())
    bid, ask = quote_at(tape, max(CLOSE_S, fills["t"].max()))
    gross = cash + q * (bid if q > 0 else ask)
    shares = int(fills["size"].sum())
    rebates, fees = rho * shares, taker_fee * abs(q)
    return {"gross": gross, "rebates": rebates, "fees": fees, "net": gross + rebates - fees,
            "shares": shares, "eod_inventory": q, "cross_cost": abs(q) * (ask - bid) / 2}


def summary(tape, res, rho=RHO, taker_fee=TAKER_FEE):
    f = res["fills"]
    s = settle(tape, f, rho, taker_fee)
    s["fills"] = len(f)
    s["capture"] = float((f["sign"] * (f["mid"] - f["price"])).mean())   # per fill, vs the mid at the fill
    inv = pnl_path(tape, f)["inventory"].abs()
    s["mean_abs_inv"], s["max_abs_inv"] = float(inv.mean()), int(inv.max())
    return s


# CELL: latency
class LatencyBroker(ReplayBroker):
    """Our orders and cancels reach the book latency_ms after we send them, and every message
    (quotes, trades, fills) reaches us latency_ms after it happens."""

    def __init__(self, tape, latency_ms=0.0, **kw):
        super().__init__(tape, **kw)
        self.L = latency_ms / 1000
        self._outbound, self._inbound = deque(), deque()

    def send_limit_order(self, side, price, size):
        self._outbound.append((self.now + self.L, super().send_limit_order, (side, price, size)))

    def cancel_order(self, side):
        self._outbound.append((self.now + self.L, super().cancel_order, (side,)))

    def _before_event(self, t):
        while self._outbound and self._outbound[0][0] <= t:
            _, action, args = self._outbound.popleft()
            action(*args)

    def _deliver(self, t, messages):
        if self.L == 0:
            return messages
        self._inbound.extend((t + self.L, m) for m in messages)
        out = []
        while self._inbound and self._inbound[0][0] <= t:
            out.append(self._inbound.popleft()[1])
        return out


# CELL: queue
class QueueBroker(LatencyBroker):
    """Pessimistic fill model: we join the back of the queue and the shares ahead of us must trade first."""

    def __init__(self, tape, **kw):
        super().__init__(tape, **kw)
        self._ahead = {}

    def _on_new_order(self, side, behind):
        shown = self.bid_size if side == "buy" else self.ask_size
        self._ahead[side] = 0.0 if behind < 0 or shown is None else shown   # inside the spread: nobody ahead

    def _on_quote(self):
        # when our price is the touch, the shares ahead of us can be no more than the displayed size
        for side, best, shown in (("buy", self.bid, self.bid_size), ("sell", self.ask, self.ask_size)):
            order = self._resting.get(side)
            if order is not None and abs(order[1] - best) < 1e-9:
                self._ahead[side] = min(self._ahead[side], shown)

    def _check_fill(self, trade):
        if self._dark:   # off-exchange prints never touch a lit queue
            return []
        fills = []
        for side in ("buy", "sell"):
            order = self._resting.get(side)
            if order is None:
                continue
            order_id, price, size = order
            through = trade.price < price - 1e-9 if side == "buy" else trade.price > price + 1e-9
            if through:                               # the whole price level traded, so we are filled
                filled = size
            elif abs(trade.price - price) < 1e-9:     # the trade eats the queue ahead of us first
                left = trade.size - self._ahead[side]
                self._ahead[side] = max(self._ahead[side] - trade.size, 0.0)
                filled = min(size, int(left)) if left >= 1 else 0
            else:
                filled = 0
            if filled:
                fills.append(OrderFilled(order_id, side, price, filled))
                del self._resting[side]
        return fills




# CELL: config
import hashlib
import json
import math
from pathlib import Path

import lightgbm as lgb
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from torch import nn

CACHE = Path("cache")          # derived from the licensed tape: never commit or share
PX = 1_000_000                 # integer price units per dollar (30% of prints are sub-penny)
TICK_PX = 10_000               # one cent in those units
US = 1_000_000                 # microseconds per second
OPEN_US, CLOSE_US = int(OPEN_S * US), int(CLOSE_S * US)

# Every setting below is fixed before any result on the test window is looked at.
CFG = {
    "ret_windows_us": [100_000, 1_000_000, 10_000_000],   # trailing mid change over 0.1 s, 1 s, 10 s
    "flow_windows_us": [1_000_000, 10_000_000],           # signed trade volume over 1 s, 10 s
    "count_window_us": 1_000_000,                         # trade count and trade-sign imbalance over 1 s
    "vol_half_life_us": 30_000_000,                       # decayed sum of squared mid changes
    "ofi_quote_windows": [1, 10, 100],                    # order flow imbalance over the last k quotes
    "ofi_windows_us": [100_000, 1_000_000],               # ... and over the last 0.1 s, 1 s
    "trade_sign_tie": 0,                                  # a print exactly at the mid gets sign 0
    "targets": {"next_move": {"kind": "clf"},             # does the next mid change go up?
                "h100ms": {"kind": "reg", "horizon_us": 100_000},
                "h1s": {"kind": "reg", "horizon_us": 1_000_000}},
    "split": [0.50, 0.75],                                # train | validation | test, as shares of 9:30-16:00
    "seed": 4170,
    # tree shape is fixed for every model, so the cost per tree is the same at every size
    "lgbm": {"num_leaves": 63, "max_depth": 8, "lambda_l2": 1.0, "feature_fraction": 1.0,
             "bagging_fraction": 1.0, "num_threads": 12, "deterministic": True, "force_row_wise": True,
             "verbosity": -1},
    # fixed tuning grid, run once: each size takes the cell with the best validation loss
    "tree_grid": {"learning_rate": [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2],
                  "min_data_in_leaf": [500, 5000]},
    "n_trees": 2000,
    "sizes": {"W1": 32, "W2": 512, "W3": 2000},
    "ridge_alphas": [1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6, 1e7],
    "logit_Cs": [1e-4, 1e-3, 1e-2, 1e-1, 1.0],
    # MLP over the current features plus the last N events; N is its size dial
    "nn": {"windows": {"NN10": 10, "NN100": 100}, "hidden": [128, 64], "batch": 4096, "lr": 1e-3,
           "max_epochs": 8, "patience": 2, "threads": 1},   # 1 thread: torch and lightgbm OpenMP clash on macOS
    "fire_rates": [0.10, 0.30],                           # shift fires on this share of training events
    "pnl_latency_ms": 1.0,
}
FEATURES = ["spread", "imbalance", "ret_100ms", "ret_1s", "ret_10s", "flow_1s", "flow_10s", "trades_1s",
            "vol_30s", "ofi_1q", "ofi_10q", "ofi_100q", "ofi_100ms", "ofi_1s", "ofi_1s_norm", "wmid_dev",
            "ms_since_move", "trade_imb_1s"]
EVENT_INPUTS = ["is_trade", "ofi_e", "trade_signed", "dmid", "spread", "imbalance", "log_dt_ms"]
FEATURE_KEYS = ("ret_windows_us", "flow_windows_us", "count_window_us", "vol_half_life_us",
                "ofi_quote_windows", "ofi_windows_us", "trade_sign_tie", "targets", "split")


def key_of(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def file_hash(path, chunk=1 << 23):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()[:16]


def data_key(tape_key, cfg=CFG):
    return key_of(tape_key, {k: cfg[k] for k in FEATURE_KEYS}, FEATURES, EVENT_INPUTS)


# CELL: convert
def to_events(tape):
    """The parsed tape as integer arrays: microsecond times, prices in 1e-6 dollars, raw sizes."""
    px = lambda x: np.round(np.nan_to_num(x) * PX).astype(np.int64)
    return {"t": np.round(tape["t"] * US).astype(np.int64), "kind": tape["kind"],
            "p1": px(tape["p1"]), "p2": px(tape["p2"]),
            "s1": np.round(tape["s1"]).astype(np.int64), "s2": np.round(tape["s2"]).astype(np.int64)}


# CELL: features
def stream_features(ev, cfg=CFG):
    """One pass over the events, updating state the way the C++ hot path will.

    Row i of X is the feature vector right after event i is applied, so it uses events 0..i only.
    Row i of E describes event i alone (the sequence network reads the last N rows of E).
    State: the last valid quote (ask > bid), the history of mid changes, trades, and order flow
    imbalance (OFI, Cont, Kukanov and Stoikov 2014) between consecutive valid quotes.
    Mids are kept as bid + ask (2 x mid) so they stay integers.
    """
    T, K, P1, P2, S1, S2 = (ev[k].tolist() for k in ("t", "kind", "p1", "p2", "s1", "s2"))
    n = len(T)
    X = np.zeros((n, len(FEATURES)))
    E = np.zeros((n, len(EVENT_INPUTS)))
    m2_out = np.zeros(n, dtype=np.int64)
    has_mid = np.zeros(n, dtype=bool)
    rw, fw, cw = cfg["ret_windows_us"], cfg["flow_windows_us"], cfg["count_window_us"]
    qw, ow = cfg["ofi_quote_windows"], cfg["ofi_windows_us"]
    o1s = ow.index(1_000_000)
    hl, tie = cfg["vol_half_life_us"], cfg["trade_sign_tie"]
    mid_t, mid_x = [], []                  # times and values (2 x mid) at which the mid changed
    rp = [0] * len(rw)                     # per return window: index of the last mid change at or before t - W
    tr_t, tr_s, tr_sign = [], [], []       # trade times, signed sizes, signs
    fp, fsum = [0] * len(fw), [0] * len(fw)
    cp, count, csign = 0, 0, 0
    ofi_cum = [0]                          # prefix sums of OFI over valid quotes
    of_t, of_e = [], []
    op, osum = [0] * len(ow), [0] * len(ow)
    bid = ask = bsz = asz = m2 = None
    v, v_t = 0.0, 0
    prev_t = None
    for i in range(n):
        t = T[i]
        e_ofi, e_trade, e_dmid = 0, 0, 0.0
        if K[i] == 0:
            b, a = P1[i], P2[i]
            if a > b:
                bs, as_ = S1[i], S2[i]
                new = b + a
                if m2 is None:
                    v_t = t
                    mid_t.append(t)
                    mid_x.append(new)
                else:
                    e_ofi = ((bs if b >= bid else 0) - (bsz if b <= bid else 0)
                             - (as_ if a <= ask else 0) + (asz if a >= ask else 0))
                    if new != m2:
                        e_dmid = (new - m2) / (2 * TICK_PX)
                        v = v * 2.0 ** (-(t - v_t) / hl) + e_dmid * e_dmid
                        v_t = t
                        mid_t.append(t)
                        mid_x.append(new)
                ofi_cum.append(ofi_cum[-1] + e_ofi)
                of_t.append(t)
                of_e.append(e_ofi)
                for k in range(len(ow)):
                    osum[k] += e_ofi
                m2, bid, ask, bsz, asz = new, b, a, bs, as_
        else:
            if m2 is None:
                sign = 0
            else:
                s = 2 * P1[i] - m2
                sign = 1 if s > 0 else (-1 if s < 0 else tie)
            e_trade = sign * S1[i]
            tr_t.append(t)
            tr_s.append(e_trade)
            tr_sign.append(sign)
            for k in range(len(fw)):
                fsum[k] += e_trade
            count += 1
            csign += sign
        for k, W in enumerate(fw):
            while fp[k] < len(tr_t) and tr_t[fp[k]] <= t - W:
                fsum[k] -= tr_s[fp[k]]
                fp[k] += 1
        while cp < len(tr_t) and tr_t[cp] <= t - cw:
            count -= 1
            csign -= tr_sign[cp]
            cp += 1
        for k, W in enumerate(ow):
            while op[k] < len(of_t) and of_t[op[k]] <= t - W:
                osum[k] -= of_e[op[k]]
                op[k] += 1
        e = E[i]
        e[0], e[1], e[2], e[3] = K[i], e_ofi, e_trade, e_dmid
        e[6] = math.log1p((t - prev_t) / 1000) if prev_t is not None else 0.0
        prev_t = t
        if m2 is None:
            continue
        has_mid[i] = True
        m2_out[i] = m2
        imb = (bsz - asz) / (bsz + asz) if bsz + asz > 0 else 0.0
        spread = (ask - bid) / TICK_PX
        e[4], e[5] = spread, imb
        row = X[i]
        row[0], row[1] = spread, imb
        for k, W in enumerate(rw):
            while rp[k] + 1 < len(mid_t) and mid_t[rp[k] + 1] <= t - W:
                rp[k] += 1
            row[2 + k] = (m2 - mid_x[rp[k]]) / (2 * TICK_PX) if mid_t[rp[k]] <= t - W else 0.0
        row[5], row[6], row[7] = fsum[0], fsum[1], count
        row[8] = math.sqrt(v * 2.0 ** (-(t - v_t) / hl))
        for k, w in enumerate(qw):
            row[9 + k] = ofi_cum[-1] - ofi_cum[max(len(ofi_cum) - 1 - w, 0)]
        row[12], row[13] = osum[0], osum[1]
        row[14] = osum[o1s] / (bsz + asz) if bsz + asz > 0 else 0.0
        row[15] = spread / 2 * imb                 # size-weighted mid minus mid, in ticks
        row[16] = (t - mid_t[-1]) / 1000
        row[17] = csign / count if count else 0.0
    return {"X": X, "E": E.astype(np.float32), "m2": m2_out, "has_mid": has_mid,
            "mid_t": np.array(mid_t, dtype=np.int64), "mid_x": np.array(mid_x, dtype=np.int64)}


def add_labels(F, t, cfg=CFG):
    """For each target: y, ok (label exists) and end (when the label is known, for purging).

    Horizon targets: mid change over the next h, in ticks (last mid at or before t + h, minus the mid now).
    next_move: 1 if the first mid change strictly after time t is up from the mid now, else 0.
    """
    for name, spec in cfg["targets"].items():
        if spec["kind"] == "reg":
            h = spec["horizon_us"]
            j = np.searchsorted(F["mid_t"], t + h, side="right") - 1
            F[f"y_{name}"] = (F["mid_x"][np.clip(j, 0, None)] - F["m2"]) / (2 * TICK_PX)
            F[f"ok_{name}"] = F["has_mid"] & (t + h <= t[-1])
            F[f"end_{name}"] = t + h
        else:
            j = np.searchsorted(F["mid_t"], t, side="right")
            jj = np.clip(j, 0, len(F["mid_t"]) - 1)
            diff = F["mid_x"][jj] - F["m2"]
            F[f"y_{name}"] = (diff > 0).astype(np.float64)
            F[f"ok_{name}"] = F["has_mid"] & (j < len(F["mid_t"])) & (diff != 0)
            F[f"end_{name}"] = F["mid_t"][jj]
    return F


def build_features(ev, tape_key, cfg=CFG):
    """Features and labels for every event, cached on disk by the tape hash and the feature settings."""
    path = CACHE / f"features_{data_key(tape_key, cfg)}.npz"
    if path.exists():
        return dict(np.load(path))
    F = add_labels(stream_features(ev, cfg), ev["t"], cfg)
    CACHE.mkdir(exist_ok=True)
    np.savez(path, **F)
    return F


# CELL: split
def split_masks(t, F, target, cfg=CFG):
    """Chronological train / validation / test over 9:30-16:00. A row is kept only if its label is
    known strictly inside its own block, so no label straddles a boundary."""
    b1, b2 = (OPEN_US + int(s * (CLOSE_US - OPEN_US)) for s in cfg["split"])
    ok, end = F[f"ok_{target}"], F[f"end_{target}"]
    return {"train": ok & (t >= OPEN_US) & (end < b1),
            "val": ok & (t >= b1) & (end < b2),
            "test": ok & (t >= b2) & (end < CLOSE_US),
            "bounds_us": (b1, b2)}


def block_rows(t, F, block, cfg=CFG):
    """Every event with a mid inside a block, labelled or not (what the strategy sees when trading)."""
    b1, b2 = (OPEN_US + int(s * (CLOSE_US - OPEN_US)) for s in cfg["split"])
    lo, hi = {"train": (OPEN_US, b1), "val": (b1, b2), "test": (b2, CLOSE_US)}[block]
    return np.flatnonzero(F["has_mid"] & (t >= lo) & (t < hi))


# CELL: models
# Every model gives a score: predicted ticks for horizon targets, 2 x P(up) - 1 for next_move.
# The quote shift fires when |score| is above a threshold set on training rows.
def val_loss(kind, score, y):
    if kind == "reg":
        return float(np.mean((score - y) ** 2))
    p = np.clip((score + 1) / 2, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_linear(X, y, masks, kind, cfg=CFG):
    """Ridge (horizon targets) or logistic regression (next_move) on standardized features, scaled
    with training rows only, penalty chosen on validation loss. Weights are folded back to raw units."""
    tr, va = masks["train"], masks["val"]
    mu, sd = X[tr].mean(0), X[tr].std(0)
    sd[sd == 0] = 1.0
    Z = lambda A: (A - mu) / sd
    grid = cfg["ridge_alphas"] if kind == "reg" else cfg["logit_Cs"]
    make = (lambda c: Ridge(alpha=c)) if kind == "reg" else (lambda c: LogisticRegression(C=c, max_iter=300))
    fits, scores = {}, {}
    for c in grid:
        m = make(c).fit(Z(X[tr]), y[tr])
        w = m.coef_.ravel() / sd
        fits[c] = {"kind": kind, "param": c, "w": w, "b": float(np.ravel(m.intercept_)[0] - w @ mu)}
        scores[c] = val_loss(kind, linear_score(fits[c], X[va]), y[va])
    best = min(scores, key=scores.get)
    return dict(fits[best], val_loss_by_param=scores)


def linear_score(r, X):
    z = X @ r["w"] + r["b"]
    return z if r["kind"] == "reg" else 2 / (1 + np.exp(-z)) - 1


def fit_trees(X, y, masks, key, params, kind, cfg=CFG):
    """One LightGBM ensemble of n_trees on the training rows, no early stopping, cached on disk.
    The first k trees of it are exactly the model boosting would give with k rounds."""
    params = dict(cfg["lgbm"], **params, seed=cfg["seed"],
                  objective="regression" if kind == "reg" else "binary")
    path = CACHE / "models" / f"lgbm_{key_of(key, params, cfg['n_trees'])}.txt"
    if path.exists():
        return lgb.Booster(model_file=str(path))
    tr = masks["train"]
    booster = lgb.train(params, lgb.Dataset(X[tr], y[tr], feature_name=FEATURES),
                        num_boost_round=cfg["n_trees"])
    path.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(path))
    return booster


def tree_score(model, X):
    p = model["booster"].predict(X, num_iteration=model["k"])
    return p if model["kind"] == "reg" else 2 * p - 1


def tune_trees(X, y, masks, key, kind, cfg=CFG):
    """Every grid cell is trained once. For each size, validation loss of that cell's first k trees.
    Each size keeps its best cell, so W1-W3 differ in tree count and learning rate, not tree shape."""
    va = masks["val"]
    rows, models = [], {}
    for lr in cfg["tree_grid"]["learning_rate"]:
        for md in cfg["tree_grid"]["min_data_in_leaf"]:
            b = fit_trees(X, y, masks, key, {"learning_rate": lr, "min_data_in_leaf": md}, kind, cfg)
            for name, k in cfg["sizes"].items():
                m = {"booster": b, "k": k, "kind": kind, "learning_rate": lr, "min_data_in_leaf": md}
                rows.append({"size": name, "learning_rate": lr, "min_data_in_leaf": md,
                             "val_loss": val_loss(kind, tree_score(m, X[va]), y[va])})
                if name not in models or rows[-1]["val_loss"] < models[name]["val_loss"]:
                    models[name] = dict(m, val_loss=rows[-1]["val_loss"])
    return pd.DataFrame(rows), models


def tree_stats(models):
    """Actual depth and node counts of each model. Bytes assume a flat 16-byte node, an estimate
    until the C++ layout is fixed."""
    def walk(node, d):
        if "leaf_value" in node:
            return 1, d
        a, da = walk(node["left_child"], d + 1)
        b, db = walk(node["right_child"], d + 1)
        return a + b + 1, max(da, db)
    rows = {}
    for name, m in models.items():
        per_tree = [walk(ti["tree_structure"], 0)
                    for ti in m["booster"].dump_model(num_iteration=m["k"])["tree_info"]]
        nodes = sum(n for n, _ in per_tree)
        rows[name] = {"trees": m["k"], "learning_rate": m["learning_rate"],
                      "min_data_in_leaf": m["min_data_in_leaf"], "nodes": nodes,
                      "max_depth": max(d for _, d in per_tree), "est_kb": nodes * 16 / 1024}
    return pd.DataFrame(rows).T


def export_models(target, models, linear, key):
    """JSON copies for the C++ port, which must match these predictions within 1e-9."""
    d = CACHE / "models"
    d.mkdir(parents=True, exist_ok=True)
    for name, m in models.items():
        (d / f"{target}_{name}_{key}.json").write_text(json.dumps(m["booster"].dump_model(num_iteration=m["k"])))
    (d / f"{target}_linear_{key}.json").write_text(json.dumps(
        {"features": FEATURES, "kind": linear["kind"], "w": linear["w"].tolist(), "b": linear["b"]}))


# CELL: nn
def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


class SeqMLP(nn.Module):
    """MLP over the current feature vector plus the last `window` event rows, flattened."""

    def __init__(self, n_flat, n_event, window, hidden):
        super().__init__()
        layers, d = [], n_flat + n_event * window
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def nn_prep(F, t, cfg=CFG):
    """Signed-log then standardize, with statistics from training-block events only."""
    b1 = OPEN_US + int(cfg["split"][0] * (CLOSE_US - OPEN_US))
    tr = F["has_mid"] & (t >= OPEN_US) & (t < b1)
    Xf, Ev = slog(F["X"]), slog(F["E"].astype(np.float64))
    Xf = (Xf - Xf[tr].mean(0)) / np.maximum(Xf[tr].std(0), 1e-12)
    Ev = (Ev - Ev[tr].mean(0)) / np.maximum(Ev[tr].std(0), 1e-12)
    return {"Xf": torch.from_numpy(Xf.astype(np.float32)), "Ev": torch.from_numpy(Ev.astype(np.float32))}


def nn_batch(prep, idx, window):
    w = torch.from_numpy(idx)[:, None] + torch.arange(-window + 1, 1)[None, :]
    ev = prep["Ev"][w.clamp(min=0)].reshape(len(idx), -1)
    return torch.cat([prep["Xf"][torch.from_numpy(idx)], ev], dim=1)


def nn_raw(model, prep, idx, window, batch=65536):
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(nn_batch(prep, idx[i:i + batch], window)).numpy()
                               for i in range(0, len(idx), batch)])


def nn_score(m, prep, idx):
    z = nn_raw(m["model"], prep, idx, m["window"])
    return z if m["kind"] == "reg" else 2 / (1 + np.exp(-z)) - 1


def train_nn(prep, y, masks, kind, window, key, cfg=CFG):
    """Adam on the training rows, early stopping on validation loss (the number of epochs is the only
    thing validation picks). Cached on disk."""
    c = cfg["nn"]
    path = CACHE / "models" / f"nn_{key_of(key, window, c, cfg['seed'])}.pt"
    torch.set_num_threads(c["threads"])
    torch.manual_seed(cfg["seed"])
    model = SeqMLP(prep["Xf"].shape[1], prep["Ev"].shape[1], window, c["hidden"])
    tr, va = np.flatnonzero(masks["train"]), np.flatnonzero(masks["val"])
    yt = torch.from_numpy(y.astype(np.float32))
    if path.exists():
        saved = torch.load(path)
        model.load_state_dict(saved["state"])
        return {"model": model, "window": window, "kind": kind, "history": saved["history"]}
    loss_fn = nn.MSELoss() if kind == "reg" else nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam(model.parameters(), lr=c["lr"])
    rng = np.random.default_rng(cfg["seed"])
    best, best_state, history, bad = np.inf, None, [], 0
    for epoch in range(c["max_epochs"]):
        model.train()
        order = rng.permutation(tr)
        for i in range(0, len(order), c["batch"]):
            idx = order[i:i + c["batch"]]
            opt.zero_grad()
            loss = loss_fn(model(nn_batch(prep, idx, window)), yt[idx])
            loss.backward()
            opt.step()
        v = float(loss_fn(torch.from_numpy(nn_raw(model, prep, va, window)), yt[va]))
        history.append(v)
        if v < best:
            best, best_state, bad = v, {k: x.clone() for k, x in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= c["patience"]:
                break
    model.load_state_dict(best_state)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": best_state, "history": history}, path)
    return {"model": model, "window": window, "kind": kind, "history": history}


# CELL: quality
def fire_thresholds(score_train, rates=CFG["fire_rates"]):
    """|score| cut-offs that make the shift fire on the given shares of training events."""
    a = np.abs(score_train)
    return {r: float(np.quantile(a, 1 - r)) for r in rates}


def quality(score, y, kind, up, thresholds):
    """Native accuracy for the model's own target, plus one yardstick shared by every target:
    when the shift fires, how often is the next mid change in the direction the shift leans?"""
    r = {}
    if kind == "reg":
        r["r2_vs_zero"] = 1 - np.mean((score - y) ** 2) / np.mean(y ** 2)
        r["corr"] = float(np.corrcoef(score, y)[0, 1])
    else:
        r["accuracy"] = float(np.mean((score > 0) == (y > 0.5)))
        r["auc"] = float(roc_auc_score(y, score))
    for rate, c in thresholds.items():
        fire = np.abs(score) > c
        r[f"fire@{rate:.0%}"] = float(fire.mean())
        r[f"next_move_hit@{rate:.0%}"] = float(np.mean((score[fire] > 0) == up[fire])) if fire.any() else np.nan
    return r


# CELL: pnl
def slice_tape(tape, t0, t1):
    """The tape restricted to [t0, t1) seconds, rebuilt the way load_tape builds it."""
    i0, i1 = np.searchsorted(tape["t"], [t0, t1], side="left")
    sub = {k: tape[k][i0:i1] for k in ("kind", "t", "p1", "p2", "s1", "s2", "dark", "good")}
    sub["day"], sub["i0"] = tape["day"], int(i0)
    quote = sub["kind"] == 0
    valid = quote & (sub["p2"] > sub["p1"])
    sub["mid_t"], sub["mid"] = sub["t"][valid], 0.5 * (sub["p1"][valid] + sub["p2"][valid])
    sub["quote_t"], sub["bid"], sub["ask"] = sub["t"][quote], sub["p1"][quote], sub["p2"][quote]
    return sub


def shift_from(sub, shift_ticks, latency_ms):
    """Quote shift in dollars for the newest event the strategy can see, given the latency.
    shift_ticks is indexed by full-tape event and is -1, 0 or +1."""
    T, i0, L = sub["t"], sub["i0"], latency_ms / 1000

    def f(broker):
        j = min(broker._i - 1, int(np.searchsorted(T, broker.now - L, side="right")) - 1)
        return float(shift_ticks[i0 + j]) * TICK if j >= 0 else 0.0
    return f


def window_pnl(sub, shift_ticks=None, latency_ms=CFG["pnl_latency_ms"]):
    """CS3 inventory skew (queue-aware fills, latency on both legs) on one window, optionally shifted.
    Starts flat. The end-of-window position is crossed at the last quote with the taker fee."""
    cfg = {} if shift_ticks is None else {"shift": shift_from(sub, shift_ticks, latency_ms)}
    res = run(sub, cfg, broker_cls=QueueBroker, latency_ms=latency_ms)
    f = res["fills"]
    s = settle(sub, f)
    out = {"net": s["net"], "gross": s["gross"], "fills": len(f), "eod_inv": s["eod_inventory"]}
    if len(f):
        out["capture"] = float((f["sign"] * (f["mid"] - f["price"])).mean())
        out["markout_5s"] = float((f["sign"] * (mid_at(sub, f["t"].values + 5) - f["price"])).mean())
    return out


# CELL: eventtime
import bisect


def decision_schedule(t_us, d_in_us, service_us):
    """Event-time rule 2 (plan v6 6.2): event i becomes visible at t_i + d_in, and the strategy handles
    events in order, one at a time. A decision starts at max(visible, previous finish) and finishes
    service_us later. Returns integer start and finish times in microseconds.

    With a constant service time s the recurrence finish_i = max(t_i + d_in, finish_{i-1}) + s has the
    closed form finish_i = s*(i+1) + max_{j<=i}(t_j + d_in - s*j), so no Python loop is needed."""
    t = np.asarray(t_us, dtype=np.int64)
    s = int(service_us)
    k = np.arange(len(t), dtype=np.int64)
    finish = s * (k + 1) + np.maximum.accumulate(t + int(d_in_us) - s * k)
    return finish - s, finish


def background_source(start_us, feat_us, model_us):
    """Event-time rule 3: background model thread. The snapshot of event i is published at
    start_i + feat_us. Whenever the worker is free it takes the newest published snapshot and finishes
    model_us later. Each decision reads its prediction at start_i + feat_us and uses the newest one
    finished by then. Returns, per decision, the index of the event whose snapshot it used (-1 if none),
    and how many snapshots the worker skipped in total."""
    pub = np.asarray(start_us, dtype=np.int64) + int(feat_us)
    n = len(pub)
    src = np.full(n, -1, dtype=np.int64)
    done_t, done_src = [], []              # finished predictions, in finish order
    free, nxt, used = 0, 0, -1             # worker free time, next decision to serve, last snapshot used
    skipped = 0
    for i in range(n):
        read = pub[i]
        # run the worker up to this read point
        while True:
            begin = max(free, pub[used + 1]) if used + 1 < n else None
            if begin is None or begin > read:
                break
            newest = int(np.searchsorted(pub, begin, side="right")) - 1   # newest snapshot published by then
            skipped += newest - used - 1
            used = newest
            free = begin + int(model_us)
            done_t.append(free)
            done_src.append(newest)
        j = bisect.bisect_right(done_t, read) - 1                           # newest prediction finished by read
        src[i] = done_src[j] if j >= 0 else -1
    return src, skipped


# CELL: lifetime
def signal_lifetime(F, t, rows, reaction_us, raw, cutoff):
    """Plan v6 6.3. For each reaction time R (2 x one-way delay + service): the share of next mid moves
    that arrive later than R after the event, i.e. moves a quote update could still act on, and the
    model's hit rate on just those moves when its shift fires. rows: labelled events of one block."""
    gap = F["end_next_move"][rows] - t[rows]
    up = F["y_next_move"][rows] > 0.5
    fired = np.abs(raw) > cutoff
    right = (raw > 0) == up
    out = []
    for R in np.atleast_1d(reaction_us):
        late = gap > R
        f = late & fired
        out.append({"reaction_us": float(R), "share_actionable": float(late.mean()),
                    "fired_share": float(f.mean()), "hit_rate_when_fired": float(right[f].mean()) if f.any() else np.nan})
    return pd.DataFrame(out)


# CELL: exchange
# Plan v7 2.1 and 6.2, design doc 4.3 and 4.6. The exchange's rules for our orders and an exact
# event-time loop around them. The C++ matcher and its deterministic simulation are ports of this
# cell, and the two must produce identical ledgers.
import heapq
from dataclasses import dataclass

from fake_broker import OrderAccepted


@dataclass
class OrderRejected:
    order_id: int
    side: str


@dataclass
class CancelResult:
    order_id: int
    side: str
    cancelled: bool       # False: the order was no longer live (already filled, rejected or cancelled)


SIDES = ("buy", "sell")
NEW_IN, CXL_IN, ACK, REJECT, CXL_DONE, CXL_NOTLIVE, FILL = range(1, 8)   # ledger record kinds
BY_QUEUE, BY_THROUGH, BY_CROSS = 1, 2, 3                                  # why a fill happened


def et_arrays(tape):
    """Integer views of the tape for the matcher: prices in $1e-6, quote sizes and trade sizes in shares."""
    ev = to_events(tape)
    quote = tape["kind"] == 0
    raw = np.round(tape["s1"]).astype(np.int64), np.round(tape["s2"]).astype(np.int64)
    assert not (raw[0][quote] % 100).any() and not (raw[1][quote] % 100).any(), "quote sizes are whole shares x 100"
    return {"t_us": ev["t"], "kind": tape["kind"], "p1": ev["p1"], "p2": ev["p2"],
            "s1": np.where(quote, raw[0] // 100, np.floor(tape["s1"]).astype(np.int64)),   # trades: int(size), as CS3
            "s2": np.where(quote, raw[1] // 100, 0),
            "lit_good": tape["good"] & ~tape["dark"]}


class Matcher:
    """The exchange's rules for our orders, in integers and with no clock of its own: every call is
    given its exchange time ex (ns). sink(ex, kind, cl_id, side, px, qty, tape_index, reason) records
    the ledger and delivers reports. Legacy calls (replace=True, cancel by side) reproduce CS3's
    FakeBroker, where a new order silently replaces the one on its side."""

    def __init__(self, X, sink, post_only=True, cross_fill=True):
        self.kind, self.p1, self.p2, self.s1, self.s2, self.ok = (X[k] for k in ("kind", "p1", "p2", "s1", "s2", "lit_good"))
        self.sink, self.post_only, self.cross_fill = sink, post_only, cross_fill
        self.live = {"buy": None, "sell": None}           # [cl_id, px, size, shares ahead]
        self.bid = self.ask = None
        self.bid_sz = self.ask_sz = 0
        self.m2 = None                                    # bid + ask of the last valid quote

    def on_new(self, cl, side, px, size, ex, replace=False):
        self.sink(ex, NEW_IN, cl, side, px, size, -1, 0)
        if replace:
            self.live[side] = None
        assert self.live[side] is None, "two live orders on one side"
        if self.post_only and self.bid is not None and (px >= self.ask if side == "buy" else px <= self.bid):
            self.sink(ex, REJECT, cl, side, px, size, -1, 0)
            return
        if self.bid is None:
            ahead = 0
        elif side == "buy":
            ahead = 0 if px > self.bid else self.bid_sz     # inside the spread: nobody ahead
        else:
            ahead = 0 if px < self.ask else self.ask_sz
        self.live[side] = [cl, px, size, ahead]
        self.sink(ex, ACK, cl, side, px, size, -1, 0)

    def on_cancel(self, cl, side, ex, by_side=False):
        self.sink(ex, CXL_IN, cl, side, 0, 0, -1, 0)
        o = self.live[side]
        if o is not None and (by_side or o[0] == cl):
            self.live[side] = None
            self.sink(ex, CXL_DONE, o[0], side, o[1], o[2], -1, 0)
        else:
            self.sink(ex, CXL_NOTLIVE, cl, side, 0, 0, -1, 0)

    def _fill(self, side, o, qty, ex, i, reason):
        self.live[side] = None
        self.sink(ex, FILL, o[0], side, o[1], qty, i, reason)

    def on_tape(self, i, ex):
        if self.kind[i] == 0:
            bid, ask = int(self.p1[i]), int(self.p2[i])
            self.bid, self.ask, self.bid_sz, self.ask_sz = bid, ask, int(self.s1[i]), int(self.s2[i])
            if ask > bid:
                self.m2 = bid + ask
            if self.cross_fill:                               # the market moved onto our resting price
                o = self.live["buy"]
                if o is not None and o[1] >= ask:
                    self._fill("buy", o, o[2], ex, i, BY_CROSS)
                o = self.live["sell"]
                if o is not None and o[1] <= bid:
                    self._fill("sell", o, o[2], ex, i, BY_CROSS)
            for side, best, shown in (("buy", bid, self.bid_sz), ("sell", ask, self.ask_sz)):
                o = self.live[side]
                if o is not None and o[1] == best:            # at the touch: no more ahead than is shown
                    o[3] = min(o[3], shown)
        elif self.ok[i]:                                      # eligible lit print
            p, q = int(self.p1[i]), int(self.s1[i])
            for side in SIDES:
                o = self.live[side]
                if o is None:
                    continue
                if (p < o[1]) if side == "buy" else (p > o[1]):
                    self._fill(side, o, o[2], ex, i, BY_THROUGH)
                elif p == o[1]:                               # the print eats the queue ahead of us first
                    left = q - o[3]
                    o[3] = max(o[3] - q, 0)
                    if left >= 1:
                        self._fill(side, o, min(o[2], left), ex, i, BY_QUEUE)


LEDGER_COLS = ["ex_ns", "kind", "cl_id", "side", "px", "qty", "tape_idx", "reason"]


class EventTimeBroker:
    """Plan v7 6.2: one exchange (Matcher) and one strategy joined by fixed one-way delays, with a fixed
    service time per strategy decision. Every step is an integer-nanosecond event, processed in one
    order: time, then [tape, our messages in the order sent] at the exchange, then [market event,
    report] at the strategy.

    The strategy handles one message per decision, like the C++ hot path: step(broker, book, cfg) is
    quote_tick (CS3 calls send_limit_order / cancel_order) or quote_tick_et (new_order / cancel by ID).
    Tape event i happens at the exchange at t_us[i] * 1000 ns and the strategy sees it d_in later.
    A decision starts at max(visible, previous finish) and its orders reach the exchange at
    finish + d_out. Reports reach the strategy d_in after the exchange sends them."""

    def __init__(self, tape, X, i0, i1, d_in_ns, d_out_ns, service_ns, post_only=True, cross_fill=True,
                 tape_first=True):
        self.tape, self.X, self.i0, self.i1 = tape, X, i0, i1
        self.d_in, self.d_out, self.service = int(d_in_ns), int(d_out_ns), int(service_ns)
        # Our messages keep the order they were sent in (one TCP connection), so cancels and new orders
        # share a priority. CS3's latency broker releases them before a tape event at the same time,
        # and v7 puts the tape first.
        self.p_tape, self.p_cxl, self.p_new = (0, 1, 1) if tape_first else (2, 0, 0)
        self.ledger, self.fills, self.orders = [], [], {}
        self.matcher = Matcher(X, self._sink, post_only, cross_fill)
        self.last_event = -1
        self.decisions = 0
        self._next_id = 1
        self._msgs, self._out = [], []
        self._heap, self._seq = [], 0

    # ---------------------------------------------------------------- strategy side API
    def poll(self):
        m, self._msgs = self._msgs, []
        return m

    def _register(self, side, price, size):
        cl = self._next_id
        self._next_id += 1
        self.orders[cl] = {"side": side, "price": price, "px": int(round(price * PX)), "size": size}
        return cl

    def new_order(self, side, price, size):
        cl = self._register(side, price, size)
        self._out.append((self.p_new, "new", cl))
        return cl

    def cancel(self, cl):
        self._out.append((self.p_cxl, "cxl", cl))

    def send_limit_order(self, side, price, size):          # CS3 call: replaces the order on that side
        self._out.append((self.p_new, "new_replace", self._register(side, price, size)))

    def cancel_order(self, side):                            # CS3 call: cancels whatever rests on that side
        self._out.append((self.p_cxl, "cxl_side", side))

    # ---------------------------------------------------------------- exchange side
    def _push(self, t, prio, item):
        heapq.heappush(self._heap, (t, prio, self._seq, item))
        self._seq += 1

    def _sink(self, ex, kind, cl, side, px, qty, i, reason):
        self.ledger.append((ex, kind, cl, side, px, qty, i, reason))
        if kind == ACK:
            msg = OrderAccepted(cl, side)
        elif kind == REJECT:
            msg = OrderRejected(cl, side)
        elif kind in (CXL_DONE, CXL_NOTLIVE):
            msg = CancelResult(cl, side, kind == CXL_DONE)
        elif kind == FILL:
            o = self.orders[cl]
            m2 = self.matcher.m2
            self.fills.append((float(self.tape["t"][i]), side, o["price"], qty, m2 / 2 / PX if m2 else np.nan, reason))
            msg = OrderFilled(cl, side, o["price"], qty)
        else:
            return
        self._push(ex + self.d_in, 4, ("report", msg))

    # ---------------------------------------------------------------- the loop
    def run(self, step, book, cfg):
        t_ex = (self.X["t_us"][self.i0:self.i1] * 1000).tolist()
        n, j, k = len(t_ex), 0, 0
        queue, busy = deque(), False
        heap, d_in = self._heap, self.d_in

        def start(now):
            inp = queue.popleft()
            if inp[0] == "market":
                i = inp[1]
                self.last_event = i
                tp = self.tape
                if tp["kind"][i] == 0:
                    msg = QuoteUpdate(float(tp["t"][i]), float(tp["p1"][i]), float(tp["p2"][i]))
                else:
                    msg = TradePrint(float(tp["t"][i]), float(tp["p1"][i]), int(tp["s1"][i]))
            else:
                msg = inp[1]
            self._msgs, self._out = [msg], []
            step(self, book, cfg)
            self.decisions += 1
            finish = now + self.service
            for prio, what, arg in self._out:
                if what in ("new", "new_replace"):
                    self.orders[arg]["sent_ns"] = finish
                    self.orders[arg]["trigger"] = self.last_event if inp[0] == "market" else -1
                self._push(finish + self.d_out, prio, (what, arg))
            self._push(finish, 5, ("done", None))

        while True:
            best, src = None, None
            if j < n:
                best, src = (t_ex[j], self.p_tape, -1), "tape"
            if k < n and (best is None or (t_ex[k] + d_in, 3, -1) < best):
                best, src = (t_ex[k] + d_in, 3, -1), "market"
            if heap and (best is None or heap[0][:3] < best):
                src = "heap"
            if src is None:
                break
            if src == "tape":
                self.matcher.on_tape(self.i0 + j, t_ex[j])
                j += 1
            elif src == "market":
                queue.append(("market", self.i0 + k))
                k += 1
                if not busy:
                    busy = True
                    start(best[0])
            else:
                now, _, _, (what, arg) = heapq.heappop(heap)
                if what == "report":
                    queue.append(("report", arg))
                    if not busy:
                        busy = True
                        start(now)
                elif what == "done":
                    busy = False
                    if queue:
                        busy = True
                        start(now)
                elif what == "new" or what == "new_replace":
                    o = self.orders[arg]
                    o["arrive_ns"] = now
                    self.matcher.on_new(arg, o["side"], o["px"], o["size"], now, replace=what == "new_replace")
                elif what == "cxl":
                    self.matcher.on_cancel(arg, self.orders[arg]["side"], now)
                else:                                             # cxl_side
                    self.matcher.on_cancel(0, arg, now, by_side=True)
        return self


def et_book(tape, i0):
    """A fresh book that has already seen the tape before event i0 (the C++ trader's warm-up), flat."""
    book = new_book()
    q = np.flatnonzero(tape["kind"][:i0] == 0)
    if len(q):
        i = q[-1]
        book["time"], book["best_bid"], book["best_ask"] = float(tape["t"][i]), float(tape["p1"][i]), float(tape["p2"][i])
        v = q[tape["p2"][q] > tape["p1"][q]]
        if len(v):
            book["mid"] = 0.5 * (float(tape["p1"][v[-1]]) + float(tape["p2"][v[-1]]))
    return book


class _OrderIds:
    """What quote_tick sees inside quote_tick_et: its CS3 send and cancel calls become cancel-by-ID plus
    a new order, and its poll only returns the messages quote_tick already understands."""

    def __init__(self, broker, om, msgs):
        self._b, self._om, self._msgs = broker, om, msgs

    def __getattr__(self, name):                 # e.g. last_event, read by the shift function
        return getattr(self._b, name)

    def poll(self):
        return self._msgs

    def _retire(self, side):
        cur = self._om["current"][side]
        if cur is not None:
            self._b.cancel(cur)
            self._om["older"].add(cur)
            self._om["current"][side] = None

    def send_limit_order(self, side, price, size):
        self._retire(side)
        self._om["current"][side] = self._b.new_order(side, price, size)

    def cancel_order(self, side):
        self._retire(side)


def quote_tick_et(broker, book, cfg):
    """quote_tick (unchanged) plus the order manager of plan v7 3.2. A fill of the current order goes to
    quote_tick as before (inventory, cash, and the side is re-sent). A fill of an order we already
    replaced changes inventory and cash only. A post-only reject clears its side so it is re-sent.
    Cancel results retire the old order."""
    om = book.setdefault("om", {"current": {"buy": None, "sell": None}, "older": set(), "max_older": 0})
    msgs = []
    for m in broker.poll():
        if isinstance(m, OrderFilled):
            if om["current"][m.side] == m.order_id:
                om["current"][m.side] = None
                msgs.append(m)
            else:
                om["older"].discard(m.order_id)
                sign = 1 if m.side == "buy" else -1
                book["inventory"] += sign * m.size
                book["cash"] -= sign * m.price * m.size
        elif isinstance(m, OrderRejected):
            if om["current"][m.side] == m.order_id:
                om["current"][m.side] = None
                book["working"][m.side] = None
        elif isinstance(m, CancelResult):
            om["older"].discard(m.order_id)
        elif not isinstance(m, OrderAccepted):
            msgs.append(m)
    quote_tick(_OrderIds(broker, om, msgs), book, cfg)
    om["max_older"] = max(om["max_older"], len(om["older"]))


def et_shift(shift_ticks):
    """cfg["shift"] for the event-time engine: the one-tick shift held after the newest market event."""
    return lambda b: float(shift_ticks[b.last_event]) * TICK if b.last_event >= 0 else 0.0


def run_et(tape, X, t0, t1, shift_ticks=None, latency_ms=1.0, service_us=0.0, ids=True, **rules):
    """The event-time engine on [t0, t1) seconds, starting flat with a warmed-up book. latency_ms is the
    one-way delay both ways (CS3's L). ids=False drives the original quote_tick through CS3's replace
    calls (for the bridge table). rules: post_only, cross_fill, tape_first."""
    i0, i1 = (int(x) for x in np.searchsorted(tape["t"], [t0, t1], side="left"))
    d = int(round(latency_ms * 1e6))
    b = EventTimeBroker(tape, X, i0, i1, d, d, int(round(service_us * 1000)), **rules)
    book = et_book(tape, i0)
    cfg = {} if shift_ticks is None else {"shift": et_shift(shift_ticks)}
    b.run(quote_tick_et if ids else quote_tick, book, cfg)
    fills = pd.DataFrame(b.fills, columns=["t", "side", "price", "size", "mid", "reason"])
    fills["sign"] = np.where(fills["side"] == "buy", 1, -1)
    ledger = pd.DataFrame(b.ledger, columns=LEDGER_COLS)
    q = int((fills["sign"] * fills["size"]).sum())
    assert q == book["inventory"], "the strategy's inventory equals the exchange's fills"
    return {"fills": fills, "ledger": ledger, "book": book, "broker": b, "sub": slice_tape(tape, t0, t1)}


def et_summary(res):
    s = settle(res["sub"], res["fills"]) if len(res["fills"]) else {"net": 0.0, "gross": 0.0, "eod_inventory": 0}
    led, f = res["ledger"], res["fills"]
    inv = np.cumsum(f["sign"] * f["size"]).abs()
    return {"net": s["net"], "gross": s["gross"], "fills": len(f), "eod_inv": s["eod_inventory"],
            "orders": int((led["kind"] == NEW_IN).sum()), "rejects": int((led["kind"] == REJECT).sum()),
            "too_late": int((led["kind"] == CXL_NOTLIVE).sum()),
            "cross_fills": int((f["reason"] == BY_CROSS).sum()), "through_fills": int((f["reason"] == BY_THROUGH).sum()),
            "queue_fills": int((f["reason"] == BY_QUEUE).sum()), "max_abs_inv": int(inv.max()) if len(f) else 0,
            "decisions": res["broker"].decisions, "max_older": res["book"].get("om", {}).get("max_older", 0)}
