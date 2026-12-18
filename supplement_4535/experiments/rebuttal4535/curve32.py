"""Run one span and budget per process. Penalties selected on train folds only."""

from capacity_expanded import (
    DATA,
    OUT,
    old,
    train_states,
    json,
    np,
    write,
    bootstrap,
    MODELS,
    sys,
)

span, B = sys.argv[1], int(sys.argv[2])
out = OUT / "curve" / span / str(B)
out.mkdir(exist_ok=True, parents=True)
rows = sorted(
    map(json.loads, (DATA / "cubes.jsonl").read_bytes().splitlines()),
    key=lambda r: (r["model"], r["page"]),
)
Y = np.array([r[span] for r in rows])
assert Y.shape == (1928, 64)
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
truth = old.flip(Y)
valid = (np.where(old.MASK, truth, -np.inf).max(2) > 1e-12) & (old.MASK.sum(1) >= 2)
results = []
for seed in range(20):
    tr = np.array(train_states(B, seed))
    held = valid.copy()
    held[:, tr] = False
    test = np.flatnonzero(~np.isin(np.arange(64), tr))
    denom = held.sum(1)
    assert denom.min() > 0
    top = np.where(old.MASK, truth, -np.inf).max(2)
    gold = (truth >= top[:, :, None] - 1e-10) & old.MASK

    def score(pred):
        v = old.flip(pred)[:, test]
        chosen = (
            v >= np.where(old.MASK[test], v, -np.inf).max(2, keepdims=True) - 1e-10
        ) & old.MASK[test]
        return (
            ((chosen & gold[:, test]).sum(2) / chosen.sum(2).clip(1)) * held[:, test]
        ).sum(1) / denom

    res = {"cc": old.score(old.cc(tau, tr), truth, held)}
    folds = list(old.KFold(4, shuffle=True, random_state=20261008).split(tr))
    D = old.W[:, 1:22].astype(float)
    losses = []
    preds = []
    for ratio in (1, 4, 16, 64, 256):
        Z = D.copy()
        Z[:, 6:] /= np.sqrt(ratio)
        pred, _, loss, _, _ = old.ridge(Z, Y, tr, folds)
        res["pair" + str(ratio)] = score(pred)
        losses.append(loss)
        preds.append(pred)
    pred, _, loss, _, _ = old.ridge(D[:, :6], Y, tr, folds)
    res["add"] = score(pred)
    losses.append(loss)
    preds.append(pred)
    best = np.argmin(losses, axis=0)
    res["cv"] = score(np.stack(preds)[best, np.arange(len(Y))])
    if B == 32:
        for order, ratio in [
            (1, 1),
            (2, 1),
            (3, 1),
            (2, 4),
            (2, 16),
            (2, 64),
            (2, 256),
        ]:
            Z = old.W[:, (old.ORDER > 0) & (old.ORDER <= order)].astype(float)
            Z[:, 6:] /= np.sqrt(ratio)
            sv = np.linalg.svd(Z[tr] - Z[tr].mean(0), compute_uv=False) ** 2
            dfs = [2, 3, 4, 5, 6, 6.5] + (
                [8, 12, 16, 20] if order > 1 and ratio == 1 else []
            )
            penalties = np.array(
                [
                    old.brentq(lambda a: (sv / (sv + a)).sum() + 1 - d, 1e-12, 1e6)
                    for d in dfs
                ]
            )
            fit, _, actual = old.solve(Z, Y, tr, penalties)
            np.testing.assert_allclose(actual, dfs, atol=1e-8)
            for d, p in zip(dfs, fit):
                key = f"df{d}_o{order}" + (f"_r{ratio}" if ratio != 1 else "")
                res[key] = score(p)
    results.append(res)
    print(span, B, seed, flush=True)
avg = {k: np.mean([r[k] for r in results], 0) for k in res}
write(
    out / "pages.csv",
    [
        dict(model=r["model"], page=r["page"], **{k: x[i] for k, x in avg.items()})
        for i, r in enumerate(rows)
    ],
)
summary = []
for j, m in enumerate(MODELS):
    sl = slice(j * 964, (j + 1) * 964)
    assert all(r["model"] == m for r in rows[sl])
    pairs = [
        (k, c) for k in avg if not k.startswith("df") for c in ("cc", "pair1") if k != c
    ]
    if B == 32:
        for k in avg:
            if k.endswith("_o2"):
                pairs.extend((k, k[:-1] + a) for a in ("1", "3") if k[:-1] + a in avg)
            elif "_o2_r" in k:
                pairs.append((k, k.split("_")[0] + "_o1"))
    dif = np.column_stack([(avg[k] - avg[c])[sl] for k, c in pairs])
    ci = bootstrap(dif)
    for i, (k, c) in enumerate(pairs):
        summary.append(
            dict(
                model=m,
                span=span,
                B=B,
                method=k,
                control=c,
                acc=avg[k][sl].mean(),
                base=avg[c][sl].mean(),
                pp=dif[:, i].mean() * 100,
                lo=ci[0, i],
                hi=ci[1, i],
            )
        )
write(out / "summary.csv", summary)
