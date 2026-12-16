import csv
import gzip
import json
import sys
from bisect import bisect_left
from pathlib import Path

if not __debug__:
    sys.exit("Run without -O to enable evidence checks")
with open("slo_windows.csv", newline="") as stream:
    rows = list(csv.DictReader(stream))
expected = {(cell, str(seed)) for cell in ("fp8", "bf16", "gptq", "awq") for seed in (1, 2, 3)}
expected.add(("fp8-mbt8192", "1"))
assert len(rows) == 170
for row in rows:
    if row["rate"] != row["capacity"]:
        continue
    expected.remove((row["cell"], row["seed"]))
    path = (
        Path(sys.argv[1])
        / f"evidence/raw/w2/{row['cell']}/open-loop/seed-{row['seed']}/ol-rate-{float(row['rate']):.2f}/records.jsonl.gz"
    )
    with gzip.open(path) as stream:
        data = sorted(
            (r for r in map(json.loads, stream) if r["offered_at_s"] >= 60),
            key=lambda x: x["offered_at_s"],
        )
    t = [r["offered_at_s"] for r in data]
    assert len(set(t)) == len(t) == int(row["n"])
    good = [
        i
        for i, r in enumerate(data)
        if r["outcome"] == "ok"
        and (r["output_tokens"] or 0) >= 2
        and r["ttft_s"] <= 1
        and r["e2e_s"] <= r["ttft_s"] + 0.05 * (r["output_tokens"] - 1)
    ]
    assert max(b - a - 1 for a, b in zip([-1, *good], [*good, len(t)], strict=True)) == int(
        row["streak"]
    )
    assert len(t) - len(good) == int(row["miss"])
    assert len(good) * 100 >= 95 * len(t)
    for w in (5, 10, 30):
        rates = []
        for start in [60, *t]:
            if start + w > t[-1]:
                break
            i, j = bisect_left(t, start), bisect_left(t, start + w)
            if j > i:
                rates.append(1 - (bisect_left(good, j) - bisect_left(good, i)) / (j - i))
        anchor = float(row[f"start{w}"])
        assert anchor in [60.0, *t] and anchor + w <= t[-1]
        left, right = bisect_left(t, anchor), bisect_left(t, anchor + w)
        assert right - left == int(row[f"total{w}"])
        assert right - left - bisect_left(good, right) + bisect_left(good, left) == int(
            row[f"miss{w}"]
        )
        assert abs(max(rates) - int(row["miss" + str(w)]) / int(row["total" + str(w)])) < 1e-10
    print(
        row["cell"],
        row["seed"],
        row["start5"],
        row["miss5"],
        row["total5"],
        row["streak"],
    )

assert not expected, expected
