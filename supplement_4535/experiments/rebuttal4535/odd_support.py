"""Fit 32 odd-size states and predict the best of all 15 unseen pairs.

This diagnostic uses fixed statements in the archived neutral/blur cubes.
It measures support prediction and pair-choice quality, not free-answer QA.
Run from any directory with python -B experiments/rebuttal4535/odd_support.py.
"""
import argparse
import hashlib
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

if __package__:
    from . import aggregate_cubes as cubes
    from . import selectors_qa as qa
else:
    import aggregate_cubes as cubes
    import selectors_qa as qa


BASE = Path(__file__).resolve().parents[2] / "results" / "rebuttal4535"
TRAIN = np.flatnonzero(qa._BITS.sum(axis=1) % 2 == 1)
TEST = np.flatnonzero(qa._BITS.sum(axis=1) == 2)
DESIGN = np.column_stack((np.ones(64), qa._DESIGN))
TOL = qa._TOL
MODELS = ("qwen3vl8b", "smolvlm2_22b")


def predict(train_scores):
    """Columns are an intercept, six main effects, then 15 pair products."""
    coef = train_scores @ DESIGN[TRAIN] / len(TRAIN)
    additive = coef[:, :7] @ DESIGN[TEST, :7].T
    return additive, additive + coef[:, 7:] @ DESIGN[TEST, 7:].T


def metric(actual, predicted):
    best = actual.max(axis=1, keepdims=True)
    correct = actual >= best - TOL
    selected = predicted >= predicted.max(axis=1, keepdims=True) - TOL
    ntie = selected.sum(axis=1)
    # Uniform selection among predicted maxima. Any actual maximum qualifies.
    hit = (correct & selected).sum(axis=1) / ntie
    regret = ((best - actual) * selected).sum(axis=1) / ntie
    mse = np.square(predicted - actual).mean(axis=1)
    return hit, regret, mse, ntie


def check():
    assert len(TRAIN) == 32 and len(TEST) == 15 and not set(TRAIN) & set(TEST)
    np.testing.assert_array_equal(DESIGN[TRAIN].T @ DESIGN[TRAIN], 32 * np.eye(22))
    # Recover each basis function from the training half only.
    base, pair = predict(DESIGN[TRAIN].T)
    np.testing.assert_array_equal(pair, DESIGN[TEST].T)
    np.testing.assert_array_equal(base[:7], pair[:7])
    np.testing.assert_array_equal(base[7:], 0)
    # A two-way prediction tie overlaps one of two measured maxima.
    hit, regret, _, ntie = metric(np.array([[1., 1., 0.]]), np.array([[0., 1., 1.]]))
    assert hit[0] == regret[0] == .5 and ntie[0] == 2


def summarize(model, span, meta, y):
    target = y[:, TEST]
    add, pair = [metric(target, pred) for pred in predict(y[:, TRAIN])]
    n = len(y)
    actual_ties = (target >= target.max(axis=1, keepdims=True) - TOL).sum(axis=1)
    # Bootstrap full pages. Keep all 15 pairs and both methods together.
    matrix = np.column_stack([*add[:3], *pair[:3]])
    rng = np.random.default_rng(cubes.BOOT_SEED)
    boot = np.empty((cubes.N_BOOT, matrix.shape[1]))
    for start in range(0, len(boot), 250):
        out = boot[start:start+250]
        ids = rng.integers(0, n, size=(len(out), n))
        out[:] = matrix[ids].mean(axis=1)
    means = np.vstack((matrix.mean(axis=0), boot))
    a_hit, a_reg, a_mse, p_hit, p_reg, p_mse = means.T
    row = dict(model=model, span=span, n_pages=n,
               actual_tied_pages=int((actual_ties > 1).sum()),
               additive_tied_pages=int((add[3] > 1).sum()),
               pairwise_tied_pages=int((pair[3] > 1).sum()),
               wins=int((pair[0] > add[0]).sum()), losses=int((pair[0] < add[0]).sum()))
    for field, values in dict(
            additive_hit_pct=100*a_hit, pairwise_hit_pct=100*p_hit,
            gain_pp=100*(p_hit-a_hit), additive_regret=a_reg, pairwise_regret=p_reg,
            regret_reduction=a_reg-p_reg, additive_rmse=np.sqrt(a_mse),
            pairwise_rmse=np.sqrt(p_mse), rmse_reduction=np.sqrt(a_mse)-np.sqrt(p_mse)
    ).items():
        row[field] = float(values[0])
        row[field+'_lo'], row[field+'_hi'] = np.quantile(values[1:], [.025, .975]).tolist()
    pages = [dict(**m, span=span, actual_max_count=int(actual_ties[i]),
                  additive_max_count=int(add[3][i]), pairwise_max_count=int(pair[3][i]),
                  additive_hit=add[0][i], pairwise_hit=pair[0][i],
                  additive_regret=add[1][i], pairwise_regret=pair[1][i],
                  additive_mse=add[2][i], pairwise_mse=pair[2][i]) for i, m in enumerate(meta)]
    return row, pages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=BASE/"qa_audit"/"final"/"cubes.jsonl")
    parser.add_argument("--pages", type=Path, default=BASE/"pages.jsonl")
    parser.add_argument("--out", type=Path, default=BASE/"odd_support")
    args = parser.parse_args()
    check()
    inputs, sources = cubes._read_runs([args.runs])
    totals, manifests, _ = cubes._coverage(inputs, [args.pages])
    assert totals["new964", None] == 964
    assert len(inputs) == 1928 and not sources[0]["duplicates"]
    assert all(m["cohort"] == "new964" and m["model"] in MODELS for m, _ in inputs)
    summary, pages = [], []
    for model in MODELS:
        subset = [(m, s) for m, s in inputs if m["model"] == model]
        assert len(subset) == 964
        for span in cubes.SPANS:
            meta = [m for m, _ in subset]
            y = np.asarray([scores[span][0] for _, scores in subset])
            row, details = summarize(model, span, meta, y)
            summary.append(row)
            pages.extend(details)
            print(model, span, *(round(row[k], 5) for k in
                               ("additive_hit_pct", "pairwise_hit_pct", "gain_pp", "gain_pp_lo",
                                "gain_pp_hi", "additive_regret", "pairwise_regret")))
    args.out.mkdir(exist_ok=True, parents=True)
    cubes._write(args.out/"summary.csv", summary)
    cubes._write(args.out/"by_page.csv", pages)
    cubes._write(args.out/"protocol.json", dict(
        purpose="Post hoc fixed-statement support diagnostic on neutral/blur cubes. No free generation.",
        outcome="Best retained pair among 15 by measured mean token log-probability.",
        fit="OLS, symmetric +/-1 coding, all 32 odd-cardinality states. Both fits share identical main effects.",
        limitation="Pair coefficients can alias complementary fourth-order terms on this half fraction.",
        train_states=TRAIN.tolist(), test_states=TEST.tolist(),
        ties="Uniform among predicted maximizers. All measured maximizers qualify.", absolute_tolerance=TOL,
        regret="Mean pagewise difference from best measured support in nats per token.",
        rmse="Square root of mean squared error across pages and all 15 pairs.",
        contrasts="Pairwise minus additive hit rate in percentage points. Error reductions are additive minus pairwise.",
        uncertainty="Pointwise paired page bootstrap, percentile 95% intervals, conditional on this design.",
        bootstrap_seed=cubes.BOOT_SEED, bootstrap_samples=cubes.N_BOOT, numpy=np.__version__,
        sources=sources, manifests=manifests, code={**cubes.CODE, Path(__file__).name:
                 hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}))


if __name__ == "__main__":
    main()
