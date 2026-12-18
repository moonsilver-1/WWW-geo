"""Compare frozen removal rankings to human votes on the exact annotated states."""

import json, os

for name in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[name] = "1"
import numpy as np
from collections import defaultdict, Counter
import selectors_qa as s
from score_qa import paired_bootstrap, write_csv, RESAMPLES
from blind import out, root, rank
import sys

forced = "--forced" in sys.argv
adaptive = "--adaptive" in sys.argv
if adaptive:
    assert forced
    from verify_cv import cv
dest = out / ("forced_cv" if adaptive else "forced32" if forced else "selectors")
dest.mkdir(exist_ok=True)


def read(n):
    return json.loads((out / n).read_text("utf8"))


key = read("key.json")
a, b = [read("labels_" + t + "_100.json") for t in "AB"]
ex = read("disclosed_items.json")
assert set(a) == set(b) == set(key) and len(set(v["page"] for v in key.values())) == 100
cube = {}
for r in map(
    json.loads, (root / "qa_audit/final/cubes.jsonl").read_text("utf8").splitlines()
):
    k = r["model"], r["page"]
    assert k not in cube
    cube[k] = r


def evaluate(score, gold, votes):
    score = np.asarray(score)
    hit = []
    for n in [1, 2]:
        cut = sorted(score, reverse=True)[n - 1]
        better = score > cut + s._TOL
        tied = np.abs(score - cut) <= s._TOL
        prob = better + (n - better.sum()) / tied.sum() * tied
        assert np.isclose(prob.sum(), n)
        hit.append(float(gold @ prob) / (1 if n == 1 else gold.sum()))
    rho = (
        np.corrcoef(rank(score), rank(votes))[0, 1]
        if np.ptp(score) > s._TOL and np.ptp(votes)
        else None
    )
    return hit + [rho]


methods = ["pairwise", "contextcite", "additive", "kernelshap", "random"]
metrics = ["top1", "recall2", "spearman"]
if forced:
    # A full-state holdout precludes the endpoint constraint of KernelSHAP.
    methods.remove("kernelshap")
data = defaultdict(list)
decisions = []
counts = Counter()
for h, x in sorted(key.items(), key=lambda item: item[1]["page"]):
    i = x["active"]
    m = x["state"]
    page = x["page"]
    assert sum(32 >> j for j in i) == m
    if -1 in a[h] + b[h]:
        counts["insufficient_any"] += 1
        continue
    if a[h] == b[h] == [-2]:
        counts["no_necessary"] += 1
        continue
    if set(a[h]) != set(b[h]):
        counts["different"] += 1
        continue
    assert set(a[h]) <= set(i)
    gold = np.array([j in a[h] for j in i], float)
    votes = 2 * gold
    counts["consensus"] += 1
    counts["necessary_" + str(len(a[h]))] += 1
    for model in ["qwen3vl8b", "smolvlm2_22b"]:
        r = cube[model, page]
        for span, nt in [
            ("whole", "n_response_tokens"),
            ("reference", "n_reference_tokens"),
        ]:
            scores = np.array(r[span])
            assert scores.shape == (64,) and np.isfinite(scores).all()
            sample = []
            for seed in range(20):
                ids = tuple(s.train_states(32, seed))
                if forced:
                    if m in ids:
                        spare = np.setdiff1d(np.arange(64), ids)
                        ids = tuple(
                            sorted(
                                (set(ids) - {m})
                                | {
                                    int(
                                        np.random.default_rng(453500 + seed).choice(
                                            spare
                                        )
                                    )
                                }
                            )
                        )
                    assert m not in ids and len(set(ids)) == 32
                    y = scores[list(ids)]
                    fits = dict(
                        pairwise=s._ridge(y, ids, 2),
                        additive=s._ridge(y, ids, 1),
                        contextcite=s._contextcite(y, np.asarray(ids), r[nt]),
                        random=(np.zeros(6),),
                    )
                    if adaptive:
                        masked = np.full((1, 64), np.nan)
                        masked[0, list(ids)] = y
                        fitted, base, _ = cv(masked, np.array(ids), s._X)
                        assert np.isfinite(fitted).all()
                        np.testing.assert_allclose(
                            base[0], fits["pairwise"][1], atol=1e-8
                        )
                        fits["pairwise"] = (s._effects(fitted[0]),)
                else:
                    fits = s._fits(scores[list(ids)], r[nt], ids)
                v = []
                for method in methods:
                    t = fits[method][0]
                    y = (t[m] if t.ndim == 2 else t)[i]
                    v.append(evaluate(y, gold, votes))
                sample.append((m not in ids, np.array(v, dtype=float)))
            for setting in ["forced"] if forced else ["standard", "held_out"]:
                rows = [z for held, z in sample if held or setting == "standard"]
                if not rows:
                    continue
                arr = np.array(rows)
                good = np.isfinite(arr[:, :-1, 2]).all(axis=1)
                avg = arr[:, :, :2].mean(axis=0)
                rho = (
                    arr[good, :-1, 2].mean(axis=0)
                    if good.any()
                    else np.full(len(methods) - 1, np.nan)
                )
                vals = np.column_stack([avg, np.r_[rho, 0.0]])
                assert np.allclose(vals[-1, :2], [gold.sum() / len(i), 2 / len(i)])
                decisions.append(
                    dict(
                        page=page,
                        id=h,
                        discussed=int(h in ex),
                        state=m,
                        active=str(i),
                        gold=str(a[h]),
                        model=model,
                        span=span,
                        setting=setting,
                        seeds=len(rows),
                        rho_seeds=int(good.sum()),
                        **{
                            method + "_" + metric: vals[j, k]
                            for j, method in enumerate(methods)
                            for k, metric in enumerate(metrics)
                        },
                    )
                )
                for group in ["all"] if h in ex else ["all", "undiscussed"]:
                    data[group, setting, model, span].append(vals)
write_csv(dest / "pages.csv", decisions)
summary = []
for (group, setting, model, span), values in sorted(data.items()):
    for k, metric in enumerate(metrics):
        mat = np.array(values)[:, :, k]
        mat = mat[np.isfinite(mat).all(axis=1)]
        delta = mat[:, 0] - mat[:, 1]
        lo, hi = paired_bootstrap(delta, seed=20261008)
        w = int(sum(delta > 1e-10))
        l = int(sum(delta < -1e-10))
        row = dict(
            group=group,
            setting=setting,
            model=model,
            span=span,
            metric=metric,
            n=len(mat),
            **dict(zip(methods, mat.mean(axis=0))),
            gain=delta.mean(),
            lo=lo,
            hi=hi,
            wins=w,
            losses=l,
            ties=len(mat) - w - l,
        )
        summary.append(row)
        if (setting == "standard" and (group == "undiscussed" or metric == "top1")) or (
            group == "undiscussed" and metric == "top1"
        ):
            print(
                group,
                setting,
                model,
                span,
                metric,
                len(mat),
                *np.round([*mat.mean(axis=0), delta.mean(), lo, hi], 4),
                w,
                l,
            )
print(counts, RESAMPLES)
write_csv(dest / "summary.csv", summary)
