"""Load exported days and build targets (plan v10, Sections 2.3 and 3.1).

Target at horizon h for a row at exchange event g (time t): the mid after the last event at or
before t + h, minus the mid after event g, in ticks ($0.01). A row is kept only if t + h is before
that day's last event in market hours, so every target is known before the close.
"""
import json
from pathlib import Path

import numpy as np

FEATURES = Path("data/features")
HORIZONS_NS = {"100us": 100_000, "300us": 300_000, "1ms": 1_000_000,
               "3ms": 3_000_000, "10ms": 10_000_000, "50ms": 50_000_000}
TICK2 = 2 * 10_000_000            # bid + ask is in 1e-9 dollars, so one tick of mid = 2e7

TRAIN = ["20260727", "20260728", "20260729", "20260730", "20260731",
         "20260803", "20260804", "20260805", "20260806", "20260807"]
VALID = ["20260810", "20260811"]
TEST = ["20260812", "20260813", "20260814"]


class Day:
    """One exported day. Arrays are memory-mapped, so loading is instant."""

    def __init__(self, day):
        d = FEATURES / day
        self.day = day
        self.manifest = json.loads((d / "manifest.json").read_text())
        self.names = self.manifest["features"]
        nf = len(self.names)
        hist = self.manifest["history"]
        self.gt = np.fromfile(d / "groups_t.i64", np.int64)
        self.gm = np.fromfile(d / "groups_m.i64", np.int64)
        self.rg = np.fromfile(d / "rows_g.u64", np.uint64).astype(np.int64)
        self.X = np.memmap(d / "rows_x.f32", np.float32, "r").reshape(-1, nf)
        self.H = np.memmap(d / "rows_h.f32", np.float32, "r").reshape(-1, hist["length"] * len(hist["fields"]))
        assert len(self.X) == len(self.rg) == len(self.H)

    def target(self, h_ns, rows=None):
        """y (ticks) and a mask of rows whose target is known before the close."""
        g = self.rg if rows is None else self.rg[rows]
        t = self.gt[g]
        j = np.searchsorted(self.gt, t + h_ns, side="right") - 1
        ok = (t + h_ns <= self.gt[-1]) & (self.gm[j] > 0) & (self.gm[g] > 0)
        y = (self.gm[j] - self.gm[g]) / TICK2
        return y.astype(np.float64), ok
