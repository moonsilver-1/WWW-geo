"""Audit QA and operating costs. Timing includes processing and device sync, excludes disk I/O and model loading."""

from source_audit import root, rows, write, paired_bootstrap, score_answer, np, ids
from odd_select import X, pairids, pairs, bits
from selectors_qa import _contextcite
from scipy.stats import binomtest
from collections import Counter
import hashlib

out = root / "fresh200"
assert (
    hashlib.sha256((out / "pages.jsonl").read_bytes()).hexdigest()
    == "bc620c813c250ebab0597a1f07a5887cd27e96b715fa57c4cfea3bc0b7bc7283"
)
pages = {r["page"]: r for r in rows(out / "pages.jsonl")}
ranks = sorted(pages, key=lambda k: hashlib.sha256(k.encode()).digest())
inputs = rows(out / "results.jsonl")
assert len(inputs) == 400
answers = []
costs = []
summary = []
timings = []
for m in ["qwen3vl8b", "smolvlm2_22b"]:
    records = [r for r in inputs if r["model"] == m]
    assert len(records) == len(set(r["page"] for r in records)) and len(records) == 200
    for r in records:
        q = r["qa"]
        p = pages[r["page"]]
        assert ranks[r["position"]] == r["page"] and q["states"] == ids.tolist()
        assert len(r["whole"]) == len(r["reference"]) == 64
        y = np.asarray(q["reference"])
        b = X[ids].T @ y / 32
        a = X[:, :7] @ b[:7]
        h = X[:, 7:] @ b[7:]
        t = min(
            [0, 0.125, 0.25, 0.5, 0.75, 1.0],
            key=lambda t: np.mean(
                ((y - a[ids] - t * h[ids]) / (1 - (7 + 15 * t) / 32)) ** 2
            ),
        )
        assert q["t"] == t
        co = _contextcite(y, ids, q["nref"])[0]
        for name, v in dict(cv=a + t * h, add=a, retain=a + h, cc=bits @ co).items():
            assert tuple(q["picks"][name]) == pairs[np.argmax(v[pairids])]
        common = dict(model=m, page=r["page"], group=p["group"])
        entry = common.copy()
        for name in ["full", "cc", "cv", "add", "retain"]:
            value, latency = (
                (q["full"], q["tf"]) if name == "full" else q["answers"][name]
            )
            scores = score_answer(value["text"], p["aliases"], p["statement"])
            for metric in ["alias_hit", "em", "abstain"]:
                entry[name + "_" + metric] = scores[metric]
            if name not in ["full", "cc", "cv"]:
                continue
            full = name == "full"
            total = (
                latency
                if full
                else latency + q["tf"] + q["ts"] + q["tp" if name == "cv" else "tc"]
            )
            tokens = value["inputs"] + (
                0 if full else q["full"]["inputs"] + q["score_tokens"]
            )
            costs.append(
                dict(
                    **common,
                    helper=2 if r.get("middle") else int(r.get("helper", False)),
                    position=r["position"],
                    method=name,
                    final_tokens=value["inputs"],
                    logical_tokens=tokens,
                    generated=value["outputs"] + (0 if full else q["full"]["outputs"]),
                    seconds=total,
                    final_seconds=latency,
                    scoring_seconds=0 if full else q["ts"],
                    batch=q["batch"],
                )
            )
        answers.append(entry)
    for g in ["all"] + sorted(set(p["group"] for p in pages.values())):
        sample = [
            r for r in answers if r["model"] == m and (g == "all" or r["group"] == g)
        ]
        for metric in ["alias_hit", "em"]:
            for name, c in [
                ("cv", "cc"),
                ("cv", "full"),
                ("cv", "add"),
                ("retain", "cc"),
            ]:
                x, y = np.array(
                    [[r[name + "_" + metric], r[c + "_" + metric]] for r in sample]
                ).T
                d = x - y
                lo, hi = paired_bootstrap(d, seed=20261008)
                w, l = int(sum(d > 0)), int(sum(d < 0))
                summary.append(
                    dict(
                        model=m,
                        group=g,
                        n=len(x),
                        metric=metric,
                        method=name,
                        control=c,
                        hits=x.sum(),
                        base=y.sum(),
                        wins=w,
                        losses=l,
                        pp=100 * d.mean(),
                        lo=100 * lo,
                        hi=100 * hi,
                        p=binomtest(w, w + l).pvalue if w + l else 1,
                    )
                )
    for name in ["cv", "cc", "full"]:
        selected = [r for r in costs if r["model"] == m and r["method"] == name]
        for subset in ["all", "primary", "helper", "middle"]:
            v = [
                r
                for r in selected
                if subset == "all"
                or r["helper"] == ["primary", "helper", "middle"].index(subset)
            ]
            if not v:
                continue
            timings.append(
                dict(
                    model=m,
                    method=name,
                    subset=subset,
                    n=len(v),
                    **{
                        k: np.mean([r[k] for r in v])
                        for k in [
                            "final_tokens",
                            "logical_tokens",
                            "generated",
                            "seconds",
                            "final_seconds",
                            "scoring_seconds",
                        ]
                    },
                    median_seconds=np.median([r["seconds"] for r in v]),
                )
            )
write(out / "qa_pages.csv", answers)
write(out / "cost_pages.csv", costs)
write(out / "qa.csv", summary)
write(out / "cost.csv", timings)
print(
    Counter((c["model"], c["batch"], c["helper"]) for c in costs if c["method"] == "cv")
)
