"""Audit paired counts, fresh-page coverage and frozen support measurements."""

import csv
import gzip
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_qa(prefix, expected):
    pages = read(prefix + "qa_pages.csv")
    assert len(pages) == len({(r["model"], r["page"]) for r in pages}) == 2 * expected
    for row in read(prefix + "qa.csv"):
        group = row.get("group", "all")
        subset = [
            p
            for p in pages
            if p["model"] == row["model"] and (group == "all" or p["group"] == group)
        ]
        assert len(subset) == int(row["n"])
        a, b = (row[key] + "_" + row["metric"] for key in ("method", "control"))
        x, y = zip(*[(int(p[a]), int(p[b])) for p in subset])
        assert sum(x) == int(row["hits"])
        assert sum(y) == int(row["base" if prefix else "baseline"])
        assert sum(i > j for i, j in zip(x, y)) == int(row["wins"])
        assert sum(i < j for i, j in zip(x, y)) == int(row["losses"])
        assert math.isclose(
            100 * (sum(x) - sum(y)) / len(x), float(row["pp"]), abs_tol=1e-9
        )
    return {(r["model"], r["page"]) for r in pages}


if __name__ == "__main__":
    prior = check_qa("", 1000)
    fresh = check_qa("fresh_", 200)
    manifest = read("manifest.csv")
    assert len({r["url"] for r in manifest}) == len(manifest) == 200
    assert len({r["image_sha256"] for r in manifest}) == 200
    assert {r["page"] for r in manifest} == {p for _, p in fresh}
    assert not {p for _, p in prior} & {p for _, p in fresh}
    with gzip.open(HERE / "support200.jsonl.gz", "rt", encoding="utf8") as stream:
        rows = [json.loads(line) for line in stream]
    assert len(rows) == 400 and {(r["model"], r["page"]) for r in rows} == fresh
    for r in rows:
        for k in ("whole", "reference"):
            assert len(r[k]) == 64 and all(math.isfinite(x) and x <= 0 for x in r[k])
    for r in read("fresh_cost.csv"):
        pages = [
            p
            for p in read("fresh_cost_pages.csv")
            if p["model"] == r["model"]
            and p["method"] == r["method"]
            and r["subset"]
            in ("all", ["primary", "helper", "middle"][int(p["helper"])])
        ]
        assert len(pages) == int(r["n"])
        for key in ("final_tokens", "logical_tokens", "seconds"):
            assert math.isclose(
                sum(float(p[key]) for p in pages) / len(pages), float(r[key])
            )
    print("Verified 2,400 page-reader QA records, 400 response cubes and cost means.")
