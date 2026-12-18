"""Verify cached generations locally using the same pointwise paired bootstrap."""

from pathlib import Path
import sys, json
import numpy as np
from score_qa import paired_bootstrap, score_answer, write_csv

root = Path("results/rebuttal4535")
pages = {
    p["page"]: p
    for p in map(json.loads, (root / "pages.jsonl").read_bytes().splitlines())
}
assert len(pages) == 1000
for name in sys.argv[1:]:
    path = root / name
    summary = []
    for m in ("smolvlm2_22b", "qwen3vl8b"):
        rows = list(map(json.loads, (path / (m + ".jsonl")).read_bytes().splitlines()))
        assert len(rows) == len(pages) and {r["page"] for r in rows} == set(pages)
        base = {
            r["page"]: r
            for r in map(
                json.loads,
                (root / "retain_v2" / (m + ".jsonl")).read_bytes().splitlines(),
            )
        }
        for r in rows:
            p = pages[r["page"]]
            assert r["model"] == m
            same = {}
            for v in (base[r["page"]], r):
                for k, mask in v["picks"].items():
                    z = tuple(mask)
                    assert len(set(z)) == 2 and 0 <= min(z) < max(z) < 6
                    assert same.setdefault(z, v["answers"][k]) == v["answers"][k]
            for k, ans in r["answers"].items():
                assert (
                    score_answer(ans, p["aliases"], p["statement"]) == r["metrics"][k]
                )
        print(m, name, "extra generations", sum(r["extra"] for r in rows))
        for metric in ["alias_hit", "em"]:
            scores = {
                k: np.array([r["metrics"][k][metric] for r in rows])
                for k in rows[0]["metrics"]
            }
            for k, x in scores.items():
                for c, y in scores.items():
                    if k == c or c not in ("cc", "add", "remove", "full"):
                        continue
                    d = x - y
                    lo, hi = paired_bootstrap(d, seed=20261008)
                    entry = dict(
                        model=m,
                        metric=metric,
                        method=k,
                        control=c,
                        n=len(x),
                        hits=x.sum(),
                        baseline=y.sum(),
                        wins=(d > 0).sum(),
                        losses=(d < 0).sum(),
                        pp=d.mean() * 100,
                        lo=lo * 100,
                        hi=hi * 100,
                    )
                    if c == "cc":
                        print(
                            metric,
                            k,
                            x.sum(),
                            y.sum(),
                            np.round([entry["pp"], lo * 100, hi * 100], 3),
                        )
                    summary.append(entry)
    write_csv(path / "summary.csv", summary)
