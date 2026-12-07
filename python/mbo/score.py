"""Score forecasts with their timing counted (plan v10, Section 4).

Every model and baseline is scored at the same decision points: exchange events s in market hours.
At each one the desk quotes around a fair value FV(s), and the question is how well FV(s) predicts
the mid h later, mid(t_s + h).

  As if instant:  FV(s) = mid(s) + f(s), the model's forecast from the book after event s itself.
  Timed:          FV(s) = P_a = mid(a) + f(a) from the newest forecast that is READY by t_s, where a
                  is the event whose book it used and ready = (finish time from the queue) + d.
                  If no forecast is ready, or the newest one is older than the horizon
                  (t_s - t_a >= h), FV(s) is the timed driftless quote below.

The driftless baseline (CS3) is held to the same timing. As if instant it quotes mid(s). Timed, it
quotes the newest mid it can know at t_s: the mid after the last event with t_a + d <= t_s (its own
compute, a few tens of ns, is ignored, which only helps it).

Skill = 1 - sum (mid(t_s+h) - FV(s))^2 / sum (mid(t_s+h) - FV_driftless(s))^2, the R^2 against CS3's
driftless forecast under the same timing. The denominator depends on d but not on the model, so skills
at a given d compare directly. A slow model loses skill because its newest ready forecast was made
from an older book, aimed at an older window, and anchored to an older price.
"""
import numpy as np

TICK2 = 2 * 10_000_000            # groups_m is bid + ask in 1e-9 dollars: one tick of mid = 2e7
BLOCK_NS = 60 * 10**9             # 1-minute blocks for the bootstrap


def targets(gt, gm, s, h_ns):
    """mid(t_s + h) in ticks and a mask of decision points whose target is known before the close."""
    t = gt[s]
    j = np.searchsorted(gt, t + h_ns, side="right") - 1
    ok = (t + h_ns <= gt[-1]) & (gm[j] > 0) & (gm[s] > 0)
    return gm[j] / TICK2, ok


def driftless(gt, gm, s, d_ns=None):
    """CS3's driftless quote in ticks: mid(s) as if instant, else the newest mid known by t_s with delay d."""
    if d_ns is None:
        return gm[s] / TICK2
    k = np.searchsorted(gt + d_ns, gt[s], side="right") - 1
    k = np.clip(k, 0, None)
    return gm[k] / TICK2


def fair_values(gt, gm, s, pred, h_ns, src=None, done=None, d_ns=0):
    """FV(s) in ticks. pred[g] is the model's forecast (ticks) from the book after event g.
    src/done: the queue's predictions (event used, finish ns). None means as if instant."""
    mid_s = gm[s] / TICK2
    if src is None:
        return mid_s + pred[s]
    ready = done + d_ns
    k = np.searchsorted(ready, gt[s], side="right") - 1        # newest forecast ready by t_s
    a = src[np.clip(k, 0, None)]
    ok = (k >= 0) & (gt[s] - gt[a] < h_ns) & (gm[a] > 0)
    return np.where(ok, gm[a] / TICK2 + pred[a], driftless(gt, gm, s, d_ns))


def block_sums(gt, s, target, fv, mid_s, open_ns):
    """Per 1-minute block: sum of squared errors of the model, of the driftless quote (mid_s, which
    may be the timed driftless quote), and counts."""
    blk = ((gt[s] - open_ns) // BLOCK_NS).astype(np.int64)
    nb = int(blk.max()) + 1
    num = np.bincount(blk, (target - fv) ** 2, nb)
    den = np.bincount(blk, (target - mid_s) ** 2, nb)
    cnt = np.bincount(blk, minlength=nb).astype(np.float64)
    return num, den, cnt


def skill(num, den):
    return 1.0 - num.sum() / den.sum()


def bootstrap_diff(num_a, num_b, den, n=4000, seed=4170):
    """Paired block bootstrap of skill(a) - skill(b): resample the same blocks for both.
    Inputs are per-block sums (blocks from every day stacked). Returns the draws."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(den), size=(n, len(den)))
    D = den[idx].sum(1)
    return (num_b[idx].sum(1) - num_a[idx].sum(1)) / D
