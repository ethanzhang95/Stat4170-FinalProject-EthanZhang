"""Placebo (plan v10, Section 4.7 check 3): pair each forecast with the price move from a different
part of the day. If skill comes from real information about the next move (and not from a bug that
lets the target leak into the forecast), the placebo skill must be about zero or below.

  python/finance/.venv/bin/python python/mbo/placebo.py <replay_dir_for_day> <day>

The target series is rotated by whole 1-minute blocks (half a day), which keeps its shape and size but
breaks its link to the forecasts.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from dataset import HORIZONS_NS, Day  # noqa: E402
from score import TICK2, targets  # noqa: E402


def main(replay_dir, day):
    D = Day(day)
    gt, gm = D.gt, D.gm
    for h, h_ns in HORIZONS_NS.items():
        s = np.arange(len(gt))
        y, ok = targets(gt, gm, s, h_ns)
        s, move = s[ok], y[ok] - gm[s[ok]] / TICK2
        shift = np.searchsorted(gt[s], gt[s][0] + (gt[s][-1] - gt[s][0]) // 2)
        moved = np.roll(move, shift)
        line = f"{day} {h:>6}"
        for f in sorted(Path(replay_dir).glob(f"*_{h}.pred.f32")):
            model = f.name.removesuffix(f"_{h}.pred.f32")
            if model.endswith("_ptr") or model.endswith("_f32"):
                continue
            p = np.fromfile(f, np.float32).astype(np.float64)[s]
            real = 1 - np.sum((move - p) ** 2) / np.sum(move ** 2)
            fake = 1 - np.sum((moved - p) ** 2) / np.sum(moved ** 2)
            line += f"  {model} {real:.3f}/{fake:+.3f}"
        print(line + "   (real / placebo)")


if __name__ == "__main__":
    main(*sys.argv[1:3])
