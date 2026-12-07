"""Reference limit order book built from Databento MBO records (plan v10, Section 2.1).

Plain Python, slow but simple. It is the reference the C++ book builder is tested against, and it is
itself tested against Databento's MBP-10 file (check_book.py).

Book rules (Databento MBO):
  A add, C cancel (size = shares removed), M modify (new price and size), R clear the book,
  T trade and F fill don't change the book (the resting order's reduction arrives as its own record).
"""
import numpy as np
import databento as db

UNDEF_PRICE = np.iinfo(np.int64).max
F_LAST = 1 << 7


def records(path, chunk=1_000_000):
    """Yield MBO record arrays from a .dbn.zst file, chunk by chunk."""
    yield from db.DBNStore.from_file(path).to_ndarray(count=chunk)


class Book:
    def __init__(self):
        self.orders = {}                       # order_id -> [side, price, size]
        self.levels = {b"B": {}, b"A": {}}     # side -> price -> [total size, order count]

    def clear(self):
        self.orders.clear()
        self.levels[b"B"].clear()
        self.levels[b"A"].clear()

    def _add_level(self, side, price, size, count):
        lv = self.levels[side].setdefault(price, [0, 0])
        lv[0] += size
        lv[1] += count
        if lv[0] <= 0 and lv[1] <= 0:
            del self.levels[side][price]

    def apply(self, action, side, price, size, oid):
        if action == b"A":
            self.orders[oid] = [side, price, size]
            self._add_level(side, price, size, 1)
        elif action == b"C":
            o = self.orders.get(oid)
            if o is None:
                return
            take = min(size, o[2])
            o[2] -= take
            gone = o[2] == 0
            self._add_level(o[0], o[1], -take, -1 if gone else 0)
            if gone:
                del self.orders[oid]
        elif action == b"M":
            o = self.orders.get(oid)
            if o is None:                      # a modify for an unseen order acts as an add
                self.apply(b"A", side, price, size, oid)
                return
            self._add_level(o[0], o[1], -o[2], -1)
            o[1], o[2] = price, size
            self._add_level(o[0], price, size, 1)
        elif action == b"R":
            self.clear()
        # T, F and N don't change the book

    def top(self, n=10):
        """Top n levels per side: lists of (price, size, count), best first."""
        bids = sorted(self.levels[b"B"].items(), key=lambda kv: -kv[0])[:n]
        asks = sorted(self.levels[b"A"].items(), key=lambda kv: kv[0])[:n]
        return ([(p, s, c) for p, (s, c) in bids], [(p, s, c) for p, (s, c) in asks])
