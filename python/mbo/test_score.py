"""Hand-made checks of the timed scoring rule (plan v10, Section 4). Run from Stat4170-FinalProject:
  python/finance/.venv/bin/python python/mbo/test_score.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from score import TICK2, block_sums, bootstrap_diff, driftless, fair_values, skill, targets  # noqa: E402


def mids(ticks):
    return np.asarray(ticks, np.int64) * TICK2


def test_targets():
    gt = np.array([0, 100, 250, 400], np.int64)
    gm = mids([10, 11, 12, 13])
    y, ok = targets(gt, gm, np.arange(4), 150)
    assert y.tolist() == [11, 12, 13, 13] and ok.tolist() == [True, True, True, False]


def test_instant_equals_ordinary_forecast():
    gt = np.array([0, 100, 250], np.int64)
    gm = mids([10, 11, 12])
    fv = fair_values(gt, gm, np.arange(3), np.array([0.5, -1.0, 0.0]), 150)
    assert fv.tolist() == [10.5, 10.0, 12.0]


def test_timed_uses_newest_ready_forecast():
    gt = np.array([0, 100, 250, 300], np.int64)
    gm = mids([10, 11, 12, 12])
    pred = np.array([2.0, 3.0, 4.0, 5.0])
    src = np.array([0, 2], np.int64)          # the queue predicted from events 0 and 2
    done = np.array([40, 290], np.int64)
    s = np.arange(4)
    # d = 0: event 0 at t=0 has nothing ready yet -> driftless; t=100 uses event 0 (ready 40);
    # t=250 still event 0 (event 2's not ready until 290); t=300 uses event 2
    fv = fair_values(gt, gm, s, pred, 1000, src, done, 0)
    assert fv.tolist() == [10, 12, 12, 16]
    # d = 70: event 0's forecast is ready at 110, so t=100 falls back to the timed driftless quote,
    # which with d = 70 only knows event 0's mid (100 + 70 > 100)
    fv = fair_values(gt, gm, s, pred, 1000, src, done, 70)
    assert fv.tolist() == [10, 10, 12, 12]


def test_expired_forecast_falls_back_to_driftless():
    gt = np.array([0, 100, 250], np.int64)
    gm = mids([10, 11, 12])
    fv = fair_values(gt, gm, np.arange(3), np.array([2.0, 0, 0]), 200, np.array([0]), np.array([10]), 0)
    assert fv.tolist() == [10, 12, 12]       # at t=250 the forecast from t=0 is older than h=200


def test_perfect_instant_forecast_has_skill_one_and_late_loses_it():
    rng = np.random.default_rng(0)
    G = 20_000
    gt = np.cumsum(rng.integers(1, 50, G)).astype(np.int64) * 1000
    gm = mids(np.cumsum(rng.integers(-1, 2, G)) + 1000)
    h = 30_000
    s = np.arange(G)
    y, ok = targets(gt, gm, s, h)
    s, y = s[ok], y[ok]
    pred = np.zeros(G)
    pred[s] = y - gm[s] / TICK2               # the perfect forecast
    mid_s = gm[s] / TICK2
    n, dd, _ = block_sums(gt, s, y, fair_values(gt, gm, s, pred, h), mid_s, 0)
    assert abs(skill(n, dd) - 1.0) < 1e-12
    late = fair_values(gt, gm, s, pred, h, np.arange(G), gt + 20_000, 0)
    n2, _, _ = block_sums(gt, s, y, late, mid_s, 0)
    assert skill(n2, dd) < skill(n, dd)


def test_timed_driftless_uses_newest_known_mid():
    gt = np.array([0, 100, 250, 300], np.int64)
    gm = mids([10, 11, 12, 13])
    assert driftless(gt, gm, np.arange(4)).tolist() == [10, 11, 12, 13]
    # with d = 60: at t=100 only event 0 is known (100 + 60 > 100); at t=300, event 2 (250 + 60 > 300)
    assert driftless(gt, gm, np.arange(4), 60).tolist() == [10, 10, 11, 11]


def test_bootstrap_identical_models_is_zero():
    num = np.array([1.0, 2.0, 3.0])
    draws = bootstrap_diff(num, num, np.array([4.0, 4.0, 4.0]), n=100)
    assert np.all(draws == 0)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
