"""Run hp_replay for every model and horizon on a set of days (plan v10, Section 5).

  python/finance/.venv/bin/python python/mbo/replay_all.py <stage> <out_root> <day> [<day> ...]

stage "valid" uses models fitted on the training days, "final" the refit ones. Models run in random
order (fixed seed) so drift in machine speed over the run doesn't line up with one model.
"""
import platform
import random
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from dataset import HORIZONS_NS  # noqa: E402

MODELS = ["wmid", "linear", "trees_small", "trees_small_ptr", "trees_small_fast", "trees_big", "trees_big_ptr",
          "trees_big_fast", "mlp", "mlp_f32", "mlp_fast"]
EXE = Path(f"cpp/build/{platform.system()}-{platform.machine()}/app/hp_replay")


def main(stage, out_root, days):
    jobs = [(m, h) for m in MODELS for h in HORIZONS_NS]
    random.Random(4170).shuffle(jobs)
    for day in days:
        out = Path(out_root) / day
        out.mkdir(parents=True, exist_ok=True)
        src = f"data/mbo_bin/mbo/xnas-itch-spy-mbo-{day}.bin"
        for m, h in jobs:
            subprocess.run([str(EXE), src, f"data/models/{stage}/cpp", m, h, str(out)], check=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
