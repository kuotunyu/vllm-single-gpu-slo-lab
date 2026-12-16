import csv
import gzip
import itertools
import json
import math
import sys
from pathlib import Path


def measure(a, width):
    # All full windows [t,t+w) anchored at an arrival, or the measurement boundary.
    i = j = m = 0
    best = None
    for t in itertools.chain([60.0], (r[0] for r in a)):
        if t + width > a[-1][0]:
            break
        while j < len(a) and a[j][0] < t + width:
            m += a[j][1]
            j += 1
        while i < j and a[i][0] < t:
            m -= a[i][1]
            i += 1
        if j > i and (best is None or m * best[1] > best[0] * (j - i)):
            best = m, j - i, t
    return best


def summarize(path):
    for board in sorted((path / "analysis/tables").glob("w2-*-open-loop/open_loop.json")):
        d = json.loads(board.read_bytes())
        cell, meta = next(iter(d["per_cell"].items()))
        for r in d["rows"]:
            assert r["discard_first_s"] == 60 and r["window_s"] == 240 and not r["suspect"]
            f = path / "evidence/raw/w2" / cell / Path(r["path"]).parent / "records.jsonl.gz"
            a = []
            counts = [0] * 4
            with gzip.open(f) as stream:
                for line in stream:
                    x = json.loads(line)
                    t = x["offered_at_s"]
                    if t < 60:
                        continue

                    if x["outcome"] != "ok" or (x["output_tokens"] or 0) < 2:
                        code = 4
                    else:
                        code = int(x["ttft_s"] > 1) + 2 * int(
                            (x["e2e_s"] - x["ttft_s"]) / (x["output_tokens"] - 1) > 0.05
                        )
                    if code:
                        counts[code - 1] += 1
                    a.append((t, int(code > 0)))
            a.sort(key=lambda x: x[0])
            n = len(a)
            m = sum(counts)
            assert n == r["window_records"] and math.isclose(
                1 - m / n, r["attainment"], abs_tol=1e-12
            ), (f, n, m, r["attainment"])
            b = max(
                (list(g) for bad, g in itertools.groupby(a, key=lambda x: x[1]) if bad),
                key=len,
                default=[],
            )
            row = dict(
                cell=cell,
                rate=r["offered_rps"],
                seed=r["seed"],
                capacity=meta["r_slo"],
                n=n,
                miss=m,
                first=counts[0],
                subsequent=counts[1],
                both=counts[2],
                other=counts[3],
                streak=len(b),
                start=b[0][0] if b else "",
                last=b[-1][0] if b else "",
            )
            for w in [5, 10, 30]:
                for k, v in zip(["miss", "total", "start"], measure(a, w), strict=True):
                    row[k + str(w)] = v
            yield row


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run without -O to enable evidence checks")
    rows = list(summarize(Path(sys.argv[1])))
    if len(rows) != 170:
        sys.exit("Expected 170 rows in the published measurement set")
    with open("slo_windows.csv", "x", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    print(len(rows), sum(x["n"] for x in rows))
