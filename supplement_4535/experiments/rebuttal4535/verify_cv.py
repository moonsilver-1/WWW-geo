"""Replay fixed response CV on fresh pages or the archived 8-unit cubes."""

from capacity_expanded import old, np, DATA, ROOT, json, sys, write
from itertools import combinations
from sklearn.linear_model import Lasso
from score_qa import paired_bootstrap

root = DATA.parents[1]


def cv(Y, tr, X):
    folds = list(old.KFold(4, shuffle=True, random_state=20261008).split(tr))
    Z = np.column_stack(
        [X] + [X[:, i] * X[:, j] for i, j in combinations(range(X.shape[1]), 2)]
    ).astype(float)
    fits = []
    losses = []
    for ratio in [1, 4, 16, 64, 256, None]:
        D = Z.copy() if ratio else X
        if ratio:
            D[:, X.shape[1] :] /= np.sqrt(ratio)
        pred, _, loss, _, _ = old.ridge(D, Y, tr, folds)
        fits.append(pred)
        losses.append(loss)
    return (
        np.stack(fits)[np.argmin(losses, axis=0), np.arange(len(Y))],
        fits[0],
        fits[-1],
    )


def evaluate(rows, out, budgets):
    out.mkdir(parents=True, exist_ok=True)
    bypage = []
    summary = []
    for span in ["whole", "reference"]:
        Y = np.array([r[span] for r in rows])
        n = Y.shape[1]
        m = n.bit_length() - 1
        assert n == 2**m and np.isfinite(Y).all()
        states = np.arange(n)
        bits = 1 << np.arange(m - 1, -1, -1)
        plus = states[:, None] | bits
        minus = states[:, None] & ~bits
        mask = (states[:, None] & bits) > 0
        X = 2 * mask.astype(float) - 1
        lp = np.minimum(
            Y
            * np.array(
                [
                    r["n_response_tokens" if span == "whole" else "n_reference_tokens"]
                    for r in rows
                ]
            )[:, None],
            -np.finfo(float).eps,
        )
        tau = lp - np.log(-np.expm1(lp))

        def effects(F):
            return (F[:, plus] - F[:, minus]) / 2

        truth = effects(Y)
        top = np.where(mask, truth, -np.inf).max(2)
        valid = (mask.sum(1) >= 2) & (top > 1e-12)
        gold = (truth >= top[:, :, None] - 1e-10) & mask
        for B in budgets:
            results = []
            for seed in range(20):
                tr = np.r_[
                    0,
                    np.sort(
                        np.random.default_rng(seed).choice(
                            states[1:-1], B - 2, replace=False
                        )
                    ),
                    n - 1,
                ]
                held = valid.copy()
                held[:, tr] = False
                assert held.any(1).all()

                def score(s):
                    s = np.where(mask, s, -np.inf)
                    pick = s >= s.max(2, keepdims=True) - 1e-10
                    return (((pick & gold).sum(2) / pick.sum(2).clip(1)) * held).sum(
                        1
                    ) / held.sum(1)

                cc = np.array(
                    [
                        Lasso(alpha=0.01, max_iter=20000, tol=1e-10)
                        .fit(mask[tr].astype(float), u)
                        .coef_
                        if np.ptp(u) > 0
                        else np.zeros(m)
                        for u in tau[:, tr]
                    ]
                )
                results.append(
                    np.column_stack(
                        [score(cc[:, None, :])]
                        + [score(effects(p)) for p in cv(Y, tr, X)]
                    )
                )
            avg = np.mean(results, axis=0)
            for r, v in zip(rows, avg):
                bypage.append(
                    dict(
                        page=r["page"],
                        model=r["model"],
                        span=span,
                        B=B,
                        cc=v[0],
                        cv=v[1],
                        original=v[2],
                        add=v[3],
                    )
                )
            for model in sorted(set(r["model"] for r in rows)):
                a = avg[[r["model"] == model for r in rows]]
                for j, k in [(1, 0), (2, 0), (1, 3)]:
                    delta = a[:, j] - a[:, k]
                    lo, hi = paired_bootstrap(delta, seed=20261008)
                    names = ["cc", "cv", "original", "add"]
                    summary.append(
                        dict(
                            model=model,
                            span=span,
                            B=B,
                            method=names[j],
                            control=names[k],
                            n=len(a),
                            acc=a[:, j].mean(),
                            base=a[:, k].mean(),
                            pp=delta.mean() * 100,
                            lo=lo * 100,
                            hi=hi * 100,
                        )
                    )
            print(span, B, flush=True)
    write(out / "support_pages.csv", bypage)
    write(out / "support.csv", summary)


if __name__ == "__main__":
    if sys.argv[1] == "eight":
        source = ROOT / "results/rebuttal4535/measurements/eight.jsonl"
        rows = list(map(json.loads, source.read_bytes().splitlines()))
        assert len(rows) == len(set((r["model"], r["page"]) for r in rows)) == 200
        evaluate(rows, root / "eight_cv", [32, 48, 64])
    elif sys.argv[1] == "fresh":
        import gzip

        data = gzip.decompress((ROOT / "validation/support200.jsonl.gz").read_bytes())
        rows = list(map(json.loads, data.splitlines()))
        assert len(rows) == len(set((r["model"], r["page"]) for r in rows)) == 400
        evaluate(rows, ROOT / "replay/fresh200", [16, 32, 48])
    else:
        raise ValueError("expected eight or fresh")
