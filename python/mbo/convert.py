"""Convert Databento .dbn.zst files to flat binary files the C++ code memory-maps (plan v10, Section 2).

Output: data/mbo_bin/<same name>.bin = a 32-byte header plus the raw records, unchanged.
  header "<4sIQQQ": magic ("MBO1" for MBO, "MP10" for MBP-10), version 1, record count,
  the first 8 bytes of the source file's SHA-256 (little-endian), and 8 reserved bytes.
Records are Databento's own C structs (56 bytes for MBO, 368 for MBP-10), so cpp/include/hp/mbo.hpp
reads them in place. A file is rebuilt only when its source hash changes.

Run from Stat4170-FinalProject:
  python/finance/.venv/bin/python python/mbo/convert.py
"""
import hashlib
import struct
from pathlib import Path

import databento as db

SRC = Path("data/databento")
OUT = Path("data/mbo_bin")
HEADER = struct.Struct("<4sIQQQ")
KINDS = {"mbo": (b"MBO1", 56), "mbp10": (b"MP10", 368)}
VERSION = 1


def source_hash(path, chunk=1 << 23):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return int.from_bytes(h.digest()[:8], "little")


def existing_hash(path):
    if not path.exists() or path.stat().st_size < HEADER.size:
        return None
    with open(path, "rb") as f:
        _, _, _, src, _ = HEADER.unpack(f.read(HEADER.size))
    return src


def convert(src, kind):
    magic, size = KINDS[kind]
    out = OUT / kind / (src.name.removesuffix(".dbn.zst") + ".bin")
    h = source_hash(src)
    if existing_hash(out) == h:
        print(f"up to date  {out.name}")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    n = 0
    with open(tmp, "wb") as f:
        f.write(HEADER.pack(magic, VERSION, 0, h, 0))
        for a in db.DBNStore.from_file(src).to_ndarray(count=1_000_000):
            assert a.dtype.itemsize == size, (src, a.dtype.itemsize)
            f.write(a.tobytes())
            n += len(a)
        f.seek(0)
        f.write(HEADER.pack(magic, VERSION, n, h, 0))
    tmp.replace(out)
    print(f"wrote       {out.name}  {n:,} records")


def main():
    if not SRC.exists():
        raise SystemExit("Run from Stat4170-FinalProject after python/download_data.py.")
    for kind in KINDS:
        for src in sorted((SRC / kind).glob("*.dbn.zst")):
            convert(src, kind)


if __name__ == "__main__":
    main()
