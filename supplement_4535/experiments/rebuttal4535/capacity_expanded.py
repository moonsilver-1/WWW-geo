"""Replay 22-coefficient and matched-df controls on the expanded 964-page cohort.

Run from the project root with python -B experiments/rebuttal4535/capacity_expanded.py
Add --span reference to rerun on the fixed reference tokens. All scoring uses
precomputed response cubes, with no test score entering a fit or penalty search.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import sys

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rebuttal_4535.selection import recheck as old
from experiments.rebuttal4535.selectors_qa import train_states

DATA = ROOT / "results/rebuttal4535/qa_audit/final"
OUT = ROOT / "results/rebuttal4535/capacity_expanded"
MODELS = ("qwen3vl8b", "smolvlm2_22b")
N_PAGES = 964
N_SEEDS = 20
N_DRAWS = 20
N_BOOT = 20000


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def projections():
    rng = np.random.default_rng(20261216)
    high = old.W[:, (old.ORDER >= 2) & (old.ORDER <= 3)]
    for _ in range(N_DRAWS):
        basis, _ = np.linalg.qr(rng.standard_normal((35, 15)), mode="reduced")
        yield np.column_stack([old.X, high @ basis])


def bootstrap(diffs):
    """Use the same index stream as aggregate_cubes.py and hold projections fixed."""
    rng = np.random.default_rng(20261008)
    n, k = diffs.shape
    boots = np.empty((N_BOOT, k))
    for start in range(0, N_BOOT, 500):
        draws = rng.integers(0, n, size=(500, n))
        draws += np.arange(500)[:, None] * n
        weights = np.bincount(draws.ravel(), minlength=draws.size).reshape(draws.shape)
        boots[start:start+500] = weights @ diffs / n
    return np.quantile(boots, [.025, .975], axis=0) * 100


def fit(rows, span):
    Y = np.asarray([r[span] for r in rows], dtype=float)
    assert Y.shape == (len(MODELS) * N_PAGES, 64)
    assert np.isfinite(Y).all() and (Y <= 0).all()
    truth = old.flip(Y)
    top = np.where(old.MASK, truth, -np.inf).max(axis=2)
    possible = (top > 1e-12) & (old.MASK.sum(axis=1) >= 2)
    winners = (truth >= top[:, :, None] - 1e-10) & old.MASK
    active = {j: (old.ORDER > 0) & (old.ORDER <= j) for j in (1, 2, 3)}
    random_designs = list(projections())
    metrics, draws, df_draws = [], [], []
    slopes = {j: [] for j in active}
    for seed in range(N_SEEDS):
        train = np.asarray(train_states(32, seed))
        test = np.setdiff1d(np.arange(64), train)
        folds = list(old.KFold(4, shuffle=True, random_state=20261008).split(train))
        valid = possible[:, test]
        n_valid = valid.sum(axis=1)
        assert (n_valid > 0).all()
        correct = winners[:, test]
        present = old.MASK[test]
        plus, minus = old.PLUS[test], old.MINUS[test]

        def score(pred):
            ranks = np.where(present, (pred[:, plus] - pred[:, minus]) / 2, -np.inf)
            chosen = ranks >= ranks.max(axis=2, keepdims=True) - 1e-10
            hit = (chosen & correct).sum(axis=2) / chosen.sum(axis=2)
            return (valid * hit).sum(axis=1) / n_valid

        res = {}
        for degree, mask in active.items():
            D = old.W[:, mask]
            pred, coef, _, df, _ = old.ridge(D, Y, train, folds)
            slopes[degree].append(coef)
            res[f"order{degree}"] = score(pred)
            res[f"df{degree}"] = df
            if seed == 0:
                held = possible.copy()
                held[:, train] = False
                np.testing.assert_allclose(res[f"order{degree}"], old.score(old.flip(pred), truth, held))
            fixed, _, fixed_df = old.solve(D, Y, train, None)
            np.testing.assert_allclose(fixed_df, 6., atol=1e-9)
            res[f"df6_order{degree}"] = score(fixed[0])
        projection, trace = [], []
        for D in random_designs:
            pred, _, _, df, _ = old.ridge(D, Y, train, folds)
            projection.append(score(pred))
            trace.append(df)
        draws.append(projection)
        df_draws.append(trace)
        res["projected22"] = np.mean(projection, axis=0)
        res["df_projected22"] = np.mean(trace, axis=0)
        metrics.append(res)
        if seed % 5 == 4:
            print(span, "splits", seed + 1, flush=True)
    means = {k: np.mean([x[k] for x in metrics], axis=0) for k in metrics[0]}
    beta = Y @ old.W / 64
    total = np.sum(old.ORDER * beta**2, axis=1)
    assert np.min(total) > 0
    for degree, mask in active.items():
        coef = np.asarray(slopes[degree])
        means[f"variance_over_varA_{degree}"] = coef.var(axis=0, ddof=1).sum(axis=1) / Y.var(axis=1)
        means[f"estimation_{degree}"] = np.mean(
            np.sum((coef - beta[:, mask])**2 * old.ORDER[mask], axis=2), axis=0) / total
        omitted = old.ORDER > degree
        means[f"omission_{degree}"] = np.sum(beta[:, omitted]**2 * old.ORDER[omitted], axis=1) / total
    return means, np.mean(draws, axis=0), np.mean(df_draws, axis=0)


def run(span):
    data = (DATA / "cubes.jsonl").read_bytes()
    meta = json.loads((DATA / "cubes/overview.json").read_text(encoding="utf8"))
    source = hashlib.sha256(data).hexdigest()
    assert source == meta["sources"][0]["sha256"]
    rows = sorted(map(json.loads, data.splitlines()), key=lambda r: (r["model"], r["page"]))
    assert all(r["cohort"] == "new964" for r in rows)
    assert [r["page"] for r in rows[:N_PAGES]] == [r["page"] for r in rows[N_PAGES:]]
    assert len(set(r["page"] for r in rows)) == N_PAGES
    with (DATA / "cubes/cohort.csv").open(encoding="utf8") as f:
        ref = {(r["model"], r["method"]): float(r["selection_accuracy"])
               for r in csv.DictReader(f) if r["span"] == span and r["budget"] == "32"}
    means, draws, trace = fit(rows, span)
    contrasts = [("order2", "projected22"), ("order2", "order1"), ("order2", "order3"),
                 ("df6_order2", "df6_order1"), ("df6_order2", "df6_order3")]
    page_rows, draw_rows, result, checks = [], [], [], []
    for j, model in enumerate(MODELS):
        ix = slice(j*N_PAGES, (j+1)*N_PAGES)
        assert all(r["model"] == model for r in rows[ix])
        for metric, method in [("order2", "pairwise"), ("order1", "additive")]:
            acc = float(means[metric][ix].mean())
            err = abs(acc - ref[model, method])
            checks.append(dict(model=model, method=method, accuracy=acc, absolute_error=err))
            assert err < 1e-10, checks[-1]
        print(model, "checked", checks[-2:], flush=True)
        rec = dict(model=model, span=span, budget=32, pages=N_PAGES,
                   **{k: float(v[ix].mean()) for k, v in means.items()})
        diffs = np.column_stack([means[a][ix] - means[b][ix] for a, b in contrasts])
        ci = bootstrap(diffs)
        for col, (a, b) in enumerate(contrasts):
            name = f"{a}_minus_{b}"
            rec[name+"_pp"] = diffs[:, col].mean()*100
            rec[name+"_lo"], rec[name+"_hi"] = ci[:, col]
            rec[name+"_positive_pages"] = (diffs[:, col] > 1e-12).sum()
        print(model, {k: round(v, 3) for k, v in rec.items() if k.endswith("_pp")}, flush=True)
        result.append(rec)
        for draw in range(N_DRAWS):
            draw_rows.append(dict(model=model, draw=draw, projected22=draws[draw, ix].mean(),
                                  df=trace[draw, ix].mean()))
        for idx in range(ix.start, ix.stop):
            page_rows.append(dict(model=model, page=rows[idx]["page"], group=rows[idx]["group"],
                                  **{k: v[idx] for k, v in means.items()}))
    path = OUT / span
    path.mkdir(parents=True, exist_ok=True)
    write(path/"controls32.csv", result)
    write(path/"pages.csv", page_rows)
    write(path/"projection_draws.csv", draw_rows)
    info = dict(source_sha256=source, implementation=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                recheck_sha256=hashlib.sha256(Path(old.__file__).read_bytes()).hexdigest(), span=span,
                budget=32, split_seeds=list(range(N_SEEDS)), projection_draws=N_DRAWS,
                projection_seed=20261216, bootstrap_seed=20261008, bootstrap_replicates=N_BOOT,
                ci="Pointwise paired-page percentile 95%, fixed projections, no multiplicity adjustment.",
                checks=checks)
    (path/"audit.json").write_text(json.dumps(info, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--span", choices=("whole", "reference"), default="whole")
    run(parser.parse_args().span)
