from capacity_expanded import OUT, old, train_states, np, write, bootstrap
import gzip, tempfile, hashlib, json
from capacity_expanded import ROOT

source = ROOT / "replay_inputs"
(OUT / "curve").mkdir(exist_ok=True, parents=True)
with tempfile.TemporaryDirectory(dir=OUT) as folder:
    from pathlib import Path

    old.ROOT = Path(folder).resolve()
    old.NEW = old.ROOT / "results/www"
    old.OLD = old.ROOT / "paper/archive/loose_files"
    for rel, digest in json.loads((source / "sha256.json").read_text()).items():
        target = (old.ROOT / rel).resolve()
        assert target.is_relative_to(old.ROOT)
        raw = gzip.decompress((source / (rel + ".gz")).read_bytes())
        assert hashlib.sha256(raw).hexdigest() == digest
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    Y, n, labels, groups, _, _ = old.load()
truth = old.flip(Y)
lp = Y * n[:, None]
tau = lp - np.log(-np.expm1(lp))
valid = (np.where(old.MASK, truth, -np.inf).max(2) > 1e-12) & (old.MASK.sum(1) >= 2)
summary = []
for B in (16, 32, 48):
    splits = []
    for seed in range(20):
        tr = np.array(train_states(B, seed))
        held = valid.copy()
        held[:, tr] = False
        folds = list(old.KFold(4, shuffle=True, random_state=20261008).split(tr))
        preds = []
        losses = []
        for r in (1, 4, 16, 64, 256, None):
            z = old.W[:, 1 : 22 if r else 7].astype(float)
            if r:
                z[:, 6:] /= np.sqrt(r)
            pred, _, loss, _, _ = old.ridge(z, Y, tr, folds)
            preds.append(pred)
            losses.append(loss)
        cv = np.stack(preds)[np.argmin(losses, axis=0), np.arange(len(Y))]
        scores = [old.score(old.cc(tau, tr), truth, held)]
        for p in [preds[0], cv]:
            scores.append(old.score(old.flip(p), truth, held))
        if B == 32:
            for degree in (1, 2):
                z = old.W[:, 1 : 7 if degree == 1 else 22].astype(float)
                z[:, 6:] /= 2
                fit, _, _ = old.solve(z, Y, tr, None)
                scores.append(old.score(old.flip(fit[0]), truth, held))
        splits.append(np.column_stack(scores))
    avg = np.mean(splits, axis=0)
    for m, sl in groups.items():
        v = avg[sl]
        for name, a, b in [("base", 1, 0), ("cv", 2, 0)] + (
            [("df6_r4_vs_add", 4, 3)] if B == 32 else []
        ):
            diff = v[:, a] - v[:, b]
            ci = bootstrap(diff[:, None])[:, 0]
            summary.append(
                dict(
                    model=m,
                    B=B,
                    method=name,
                    n=len(v),
                    pp=diff.mean() * 100,
                    lo=ci[0],
                    hi=ci[1],
                )
            )
    print(B, flush=True)
write(OUT / "curve" / "legacy.csv", summary)
