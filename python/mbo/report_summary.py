"""Write the small result files that report/report.ipynb reads into report/summary/.

  python python/mbo/report_summary.py

Copies the scores, picks, verdict, timings and queue race from data/, and computes three summaries from
the test days: the placebo, events per microsecond after a mid change (Section 7.4), and weighted-mid
forecasts that took far longer than usual (Section 9.4). Everything written is an aggregate. No prices or
orders leave data/. Timing extras that only infra/aws/bench.sh makes (repeats, cold cache, group sizes,
machine info) are kept as they are when that run is missing.
"""
import contextlib
import io
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import placebo  # noqa: E402
from dataset import TEST, Day  # noqa: E402

REPLAY = Path("data/replay")
OUT = Path("report/summary")
VALID = ["20260810", "20260811"]


def first(*paths):
    return next((Path(p) for p in paths if Path(p).exists()), None)


def copy(src, dst):
    if src is None or not Path(src).exists():
        print("kept existing", dst)
        return
    (OUT / dst).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, OUT / dst)


def copy_dir(src, dst, pattern="*.json", skip=()):
    if src is None or not Path(src).exists():
        print("kept existing", dst)
        return
    for f in sorted(Path(src).glob(pattern)):
        if f.name not in skip:
            copy(f, Path(dst) / f.name)


# Scores, picks and the verdict (the AWS run if present, otherwise the README's Level 2 outputs)
copy(first(REPLAY / "aws_valid.npz", REPLAY / "valid.npz"), "valid.npz")
copy(REPLAY / "final.npz", "test.npz")
copy(REPLAY / "final.judged.json", "test.judged.json")
copy("frozen/pairs_validation.json", "pairs_validation.json")
copy("frozen/freeze.json", "freeze.json")

# Timings
for day in VALID:
    copy_dir(first(REPLAY / "aws_valid" / day, REPLAY / "valid" / day), f"timing/main/{day}")
for day in TEST:
    copy_dir(REPLAY / "final" / day, f"timing/test/{day}", skip={"queue_race_1ms.json"})
for rep in sorted((REPLAY / "aws_valid_reps").glob("rep*")):
    copy_dir(rep, f"timing/reps/{rep.name}")
copy_dir(first(REPLAY / "cold"), "timing/cold")
for g in sorted((REPLAY / "aws_gsweep").glob("g*")):
    copy_dir(g, f"timing/gsweep/{g.name}")
copy_dir(first(REPLAY / "valid_opt" / "20260810"), "timing/mac", pattern="*_1ms.json")
for f in ("machine_valid.txt", "machine_test.txt", "group.env"):
    copy(first(Path("results/bench") / f), f"timing/{f}")

# Queue race
for day in TEST:
    copy(REPLAY / "final" / day / "queue_race_1ms.json", f"queue_race/{day}.json")

# Placebo: placebo.py prints "model real/placebo" pairs, saved here as JSON
out = {}
for day in TEST:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        placebo.main(REPLAY / "final" / day, day)
    out[day] = {line.split()[1]: {m: {"real": float(r), "placebo": float(p)}
                                  for m, r, p in re.findall(r"(\w+) (-?[\d.]+)/([+-][\d.]+)", line)}
                for line in buf.getvalue().splitlines()}
(OUT / "placebo_test.json").write_text(json.dumps(out))

# Events per microsecond after a mid change (Section 7.4)
gaps = {"bin_us": 1, "max_us": 100, "days": {}}
for day in TEST:
    D = Day(day)
    gt, gm = np.asarray(D.gt), np.asarray(D.gm)
    changed = np.r_[False, np.diff(gm) != 0]
    last = np.maximum.accumulate(np.where(changed, np.arange(len(gt)), 0))
    age_us = ((gt - gt[last]) / 1e3)[(last > 0) & ~changed]
    counts, _ = np.histogram(age_us, np.arange(0, 101))
    gaps["days"][day] = {"events": int(len(gt)), "mid_changes": int(changed.sum()), "counts": counts.tolist()}
(OUT / "event_gaps.json").write_text(json.dumps(gaps))

# Weighted-mid forecasts far slower than its usual 49 ns, a sign of a pause from outside the model (Section 9.4)
pauses = {"model": "wmid_10ms", "thresholds_ns": [2_000, 10_000, 50_000], "days": {}}
for day in TEST:
    p = np.fromfile(REPLAY / "final" / day / "wmid_10ms.p.f32", np.float32)
    pauses["days"][day] = {"forecasts": int(len(p)), "p50_ns": float(np.median(p)),
                           "over": {str(t): int((p > t).sum()) for t in pauses["thresholds_ns"]}}
(OUT / "pauses.json").write_text(json.dumps(pauses, indent=1))
print("wrote", OUT)
