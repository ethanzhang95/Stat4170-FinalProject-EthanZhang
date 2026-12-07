"""Check the reference book (book.py) against Databento MBP-10: top 10 levels per side, price, size and
order count, at every MBP-10 record. Run from Stat4170-FinalProject:
  python/finance/.venv/bin/python python/mbo/check_book.py <mbo.dbn.zst> <mbp10.dbn.zst> [max_checks]
"""
import sys, numpy as np, databento as db
sys.path.insert(0, "python/mbo")
from book import Book, records
mbo_p, mbp_p = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 10**12

# MBP-10 into plain arrays
cols = ["ts_event", "sequence", "action", "flags"] + [f"{s}_{k}_{i:02d}" for i in range(10) for s in ("bid", "ask") for k in ("px", "sz", "ct")]
mbp = np.concatenate([a[cols] for a in db.DBNStore.from_file(mbp_p).to_ndarray(count=1_000_000)])
print("mbp records:", len(mbp))

book = Book()
j = 0                     # next MBP record to check
checked = bad = 0
first_bad = []
seq_back = 0
prev_seq = -1
for chunk in records(mbo_p):
    for r in chunk:
        seq = int(r["sequence"])
        if seq < prev_seq: seq_back += 1
        prev_seq = seq
        book.apply(r["action"], r["side"], int(r["price"]), int(r["size"]), int(r["order_id"]))
        # compare every MBP record whose (ts, seq) is now reached, but only at the end of an MBO event
        if not (int(r["flags"]) & 128):
            continue
        while j < len(mbp) and (int(mbp["ts_event"][j]), int(mbp["sequence"][j])) <= (int(r["ts_event"]), seq):
            # only compare the last MBP record of this position
            if j + 1 < len(mbp) and (int(mbp["ts_event"][j+1]), int(mbp["sequence"][j+1])) <= (int(r["ts_event"]), seq):
                j += 1; continue
            bids, asks = book.top()
            ok = True
            for i in range(10):
                for side, lv in (("bid", bids), ("ask", asks)):
                    px, sz, ct = lv[i] if i < len(lv) else (np.iinfo(np.int64).max, 0, 0)
                    if (px, sz, ct) != (int(mbp[f"{side}_px_{i:02d}"][j]), int(mbp[f"{side}_sz_{i:02d}"][j]), int(mbp[f"{side}_ct_{i:02d}"][j])):
                        ok = False
            checked += 1
            if not ok:
                bad += 1
                if len(first_bad) < 3:
                    first_bad.append((j, i))
            j += 1
            if checked >= N: break
        if checked >= N: break
    if checked >= N: break
print("checked:", checked, " mismatched:", bad, " share ok: %.6f" % (1 - bad / max(checked, 1)))
print("first mismatches at mbp index:", first_bad, " mbo sequence went backwards:", seq_back)
