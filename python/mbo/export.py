"""Run the C++ feature exporter (cpp/app/export_features.cpp) on every day (plan v10, Section 3.2).

Each day goes to data/features/<yyyymmdd>/. A day is redone only when its source file or the export
settings change. Rows are a fixed pseudo-random 1 in STRIDE sample of exchange events (the same rule
on every day); every event's time and mid is always written, so targets are exact.

Run from Stat4170-FinalProject after python/mbo/convert.py and building the C++ (cpp/test.sh):
  python/finance/.venv/bin/python python/mbo/export.py
"""
import json
import platform
import subprocess
from pathlib import Path

STRIDE = 10
SEED = 4170
SRC = Path("data/mbo_bin/mbo")
OUT = Path("data/features")
EXE = Path(f"cpp/build/{platform.system()}-{platform.machine()}/app/hp_export")


def header_hash(path):
    with open(path, "rb") as f:
        return int.from_bytes(f.read(32)[16:24], "little")


def main():
    if not EXE.exists():
        raise SystemExit(f"{EXE} not found. Build the C++ first (cpp/test.sh).")
    for src in sorted(SRC.glob("*.bin")):
        day = src.stem.rsplit("-", 1)[-1]
        out = OUT / day
        man = out / "manifest.json"
        if man.exists():
            m = json.loads(man.read_text())
            if (m["source_hash"] == header_hash(src) and m["stride"] == STRIDE and m["seed"] == SEED
                    and (out / "groups_ac.i32").exists()):
                print(f"up to date  {day}  {m['n_rows']:,} rows")
                continue
        out.mkdir(parents=True, exist_ok=True)
        subprocess.run([str(EXE), str(src), str(out), str(STRIDE), str(SEED)], check=True)


if __name__ == "__main__":
    main()
