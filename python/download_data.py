"""Download the Databento data for the final project (plan v10, Section 2).

SPY on Nasdaq (XNAS.ITCH):
  - MBO for each full trading day (the book builder needs the whole session)
  - MBP-10 for Aug 12 market hours only (the book builder check)

Shows the cost first and asks before spending any credits. Files go to
data/databento/ (gitignored, licensed: never commit or share publicly).
Every download is logged to data/databento/download_log.jsonl.

Run from Stat4170-FinalProject/:
  python/finance/.venv/bin/python python/download_data.py              # Aug 12 only
  python/finance/.venv/bin/python python/download_data.py --all        # all 15 days
"""
import argparse
import getpass
import hashlib
import json
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import databento as db

DATASET = "XNAS.ITCH"
SYMBOL = "SPY"
OUT = Path("data/databento")
FIRST_DAY = "2026-08-12"
ALL_DAYS = ["2026-07-27", "2026-07-28", "2026-07-29", "2026-07-30", "2026-07-31",
            "2026-08-03", "2026-08-04", "2026-08-05", "2026-08-06", "2026-08-07",
            "2026-08-10", "2026-08-11", "2026-08-12", "2026-08-13", "2026-08-14"]
MBP10_DAY = "2026-08-12"
MARKET_UTC = ("T13:30", "T20:00")   # 9:30 to 16:00 New York time in August (UTC-4)


def requests(days):
    """One (schema, start, end, file) per download."""
    out = []
    for d in days:
        nxt = (date.fromisoformat(d) + timedelta(days=1)).isoformat()
        out.append(("mbo", d, nxt, OUT / "mbo" / f"xnas-itch-spy-mbo-{d.replace('-', '')}.dbn.zst"))
    if MBP10_DAY in days:
        out.append(("mbp-10", MBP10_DAY + MARKET_UTC[0], MBP10_DAY + MARKET_UTC[1],
                    OUT / "mbp10" / f"xnas-itch-spy-mbp10-{MBP10_DAY.replace('-', '')}.dbn.zst"))
    return out


def sha256(path, chunk=1 << 23):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def count_records(path):
    store = db.DBNStore.from_file(path)
    return sum(len(a) for a in store.to_ndarray(count=1_000_000))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="all 15 days instead of Aug 12 only")
    args = ap.parse_args()
    if not Path("python/download_data.py").exists():
        raise SystemExit("Run this from the Stat4170-FinalProject folder.")

    key = os.environ.get("DATABENTO_API_KEY") or getpass.getpass("Databento API key (hidden): ")
    client = db.Historical(key)
    todo = requests(ALL_DAYS if args.all else [FIRST_DAY])

    plan, total = [], 0.0
    for schema, start, end, path in todo:
        q = dict(dataset=DATASET, symbols=[SYMBOL], stype_in="raw_symbol", schema=schema, start=start, end=end)
        n = client.metadata.get_record_count(**q)
        if path.exists() and count_records(path) == n:
            print(f"have     {path.name}  ({n:,} records)")
            continue
        cost = client.metadata.get_cost(**q)
        total += cost
        plan.append((q, n, cost, path))
        print(f"to get   {path.name}  {n:,} records  ${cost:.2f}")

    if not plan:
        print("Nothing to download.")
        return
    if input(f"Total ${total:.2f}. Download now? [y/N] ").strip().lower() != "y":
        print("Stopped. Nothing was spent.")
        return

    OUT.mkdir(parents=True, exist_ok=True)
    for q, n, cost, path in plan:
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {path.name} ...", flush=True)
        client.timeseries.get_range(**q, path=path)
        got = count_records(path)
        entry = {"file": str(path), "dataset": DATASET, "symbol": SYMBOL, "schema": q["schema"],
                 "start": q["start"], "end": q["end"], "records_expected": n, "records_read": got,
                 "cost_usd": cost, "bytes": path.stat().st_size, "sha256": sha256(path),
                 "databento_version": db.__version__,
                 "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        with open(OUT / "download_log.jsonl", "a") as f:
            f.write(json.dumps(entry) + "\n")
        status = "ok" if got == n else "RECORD COUNT MISMATCH"
        print(f"  {status}: {got:,} of {n:,} records, {entry['bytes'] / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
