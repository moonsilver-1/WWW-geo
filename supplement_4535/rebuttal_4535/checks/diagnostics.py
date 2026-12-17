"""Post-hoc diagnostics for submission 4535. Run locally with Python, numpy, sklearn.

Reads only existing records. Carrier comparisons reuse four model-task series.
Retention uses every held-out configuration with >=2 units, before filtering on
unknown effects. It ranks for removal, then measures the support of retaining
only that block. This is a target-mismatch check, not free generation.
"""
from itertools import combinations, product
from pathlib import Path
import csv, json, hashlib

import numpy as np
from sklearn.linear_model import Lasso
from sklearn.model_selection import KFold

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
X = np.array(list(product((-1, 1), repeat=6)))
I = np.arange(64)[:, None]
MASK = 2 ** np.arange(5, -1, -1)
PLUS, MINUS = I | MASK, I & ~MASK
PAIRS = np.column_stack([X[:, i] * X[:, j] for i, j in combinations(range(6), 2)])
Z = np.column_stack([X, PAIRS])
HASH = {}


def load(path):
    raw = (ROOT / path).read_bytes()
    HASH[path] = hashlib.sha256(raw).hexdigest()
    return [json.loads(line) for line in raw.splitlines()]


def save(name, rows):
    with (OUT / (name + '.csv')).open('w', newline='', encoding='utf8') as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def effects(y):
    return (y[PLUS] - y[MINUS]) / 2


def ridge(z, y, train, penalty):
    center = z[train].mean(axis=0)
    u = z[train] - center
    beta = np.linalg.solve(u.T @ u + penalty * np.eye(u.shape[1]), u.T @ (y[train]-y[train].mean()))
    return (z-center) @ beta + y[train].mean()


def fitted(z, y, train):
    folds = list(KFold(4, shuffle=True, random_state=20261008).split(train))
    def loss(a):
        return np.mean([np.mean((y[train[v]]-ridge(z, y, train[t], a)[train[v]])**2) for t,v in folds])
    a = min([.01,.1,1.,10.], key=loss)
    return ridge(z, y, train, a)


def winners(scores):
    scores = np.where(X > 0, scores, -np.inf)
    return np.isclose(scores, scores.max(axis=1, keepdims=True), rtol=0, atol=1e-10)


def hit(pred, truth, sel):
    assert np.all(pred[sel].sum(axis=1) >= 1)
    return np.mean((pred[sel] & truth[sel]).sum(axis=1)/pred[sel].sum(axis=1))


def eligible(d):
    return ((X>0).sum(axis=1)>=2) & (np.where(X>0,d,-np.inf).max(axis=1)>1e-12)


def carriers():
    # Fit the nearest gradient over all 64 states, independently of the support fit.
    incidence = (np.eye(64)[PLUS] - np.eye(64)[MINUS]).reshape(-1,64)/2
    pinv = np.linalg.pinv(incidence, rcond=1e-12)
    rows = []
    for engine in ['qwen3b', 'internvl3-2b']:
        raw = load(f'results/carrier_fact_control/carrier_{engine}.jsonl')
        assert len(raw)==512 and all(r['parse_ok'] for r in raw)
        for task in ['t1_solar','t3_ev']:
            assert len({(r['question'],r['statement']) for r in raw if r['task']==task})==1
            for rep in ['chart','text','table','info']:
                bystate = {tuple(r['state']):r for r in raw if (r['task'],r['rep'])==(task,rep)}
                rr = [bystate[tuple(x)] for x in X]
                y = np.array([r['A_j'] for r in rr])
                d = effects(y)
                c = np.array([r['p'] for r in rr])
                h = c[PLUS,np.arange(6)]
                proj = (incidence @ (pinv @ h.ravel())).reshape(64,6)
                r = np.mean(np.sum((h-proj)**2,axis=1))
                energy = np.var(h,axis=0).sum()
                assert energy>1e-12
                curl = sum(np.mean((effects(h[:,i])[:,j]-effects(h[:,j])[:,i])**2)
                           for i,j in combinations(range(6),2))
                assert curl/6-1e-10<=r<=curl/2+1e-10
                acc = []
                for seed in range(20):
                    rng = np.random.default_rng(seed)
                    train = np.sort(np.r_[0,63,rng.choice(np.arange(1,63),30,replace=False)])
                    sel = eligible(d) & ~np.isin(np.arange(64),train)
                    assert sel.any()
                    acc.append([hit(winners(effects(fitted(z,y,train))),winners(d),sel) for z in [X,Z]])
                m1,m2 = np.mean(acc,axis=0)
                rows.append(dict(reader=engine,task=task,carrier=rep,kappa=r/energy,
                             pair_variance_fraction=np.sum((PAIRS.T@y/64)**2)/np.var(y),
                             additive_accuracy=m1,pair_accuracy=m2,gain_pp=(m2-m1)*100))
    save('carrier_detail',rows)
    means = []
    for rep in ['chart','text','table','info']:
        group = [r for r in rows if r['carrier']==rep]
        means.append(dict(carrier=rep,n_series=len(group),**{k:np.mean([r[k] for r in group])
                      for k in list(rows[0])[3:]},positive=sum(r['gain_pp']>1e-10 for r in group)))
    save('carrier_means',means)


def real_pages():
    rows = []
    for model in ['qwen3vl8b','internvl35_8b','smolvlm2_22b','pixtral12b','phi4vision15b',
                  'qwen3vl8b_multisite','smolvlm2_22b_multisite']:
        raw = load(f'results/www/{model}.jsonl')
        arch = load(f'results/www/{model}_budget_runs.jsonl')
        bystate = {(r['page'],tuple(r['state'])):r for r in raw}
        assert len(bystate)==len(raw)
        for ch,nkey in [('A_j','n_response_tokens'),('A_reference','n_reference_tokens')]:
            for page in sorted({r['page'] for r in raw if r['split']=='transfer'}):
                rr = [bystate[page,tuple(x)] for x in X]
                y = np.array([r[ch] for r in rr])
                d = effects(y)
                n = rr[0][nkey]
                assert all(r[nkey]==n for r in rr)
                tau = n*y - np.log(-np.expm1(n*y))
                runs = [a for a in arch if a['page']==page and a['budget']==32 and a['score_channel']==ch]
                assert sorted(a['seed'] for a in runs)==list(range(20))
                vals = []
                for run in runs:
                    train = np.array(run['train_states'])
                    test = np.isin(np.arange(64),run['test_states'])
                    sel = test & eligible(d)
                    structural = test & ((X>0).sum(axis=1)>=2)
                    pw = effects(ridge(Z, y, train, run['ridge_alpha']))
                    cc = Lasso(alpha=.01, max_iter=20000,tol=1e-8).fit((X[train]+1)/2,tau[train]).coef_
                    pred = dict(pairwise=winners(pw),contextcite=winners(cc),random=X>0)
                    for m in ['pairwise','contextcite']:
                        if sel.any():
                            assert abs(hit(pred[m],winners(d),sel)-run['methods'][m]['selection_accuracy'])<1e-8
                    eaq = run['methods']['reported']
                    assert eaq['n_eligible_states']==sel.sum()
                    assert eaq['n_valid_decisions']==sum(rr[i]['parse_ok'] for i in np.where(sel)[0])
                    valid = eaq['n_valid_decisions']
                    # One real unit, other five neutral. Singleton scores may have been
                    # queried at training time, unlike the held-out decision contexts.
                    one = {m:np.mean((p[structural] @ y[MASK])/p[structural].sum(axis=1)) for m,p in pred.items()}
                    vals.append(dict(all_six=y[63],available=y[structural].mean(),**one,
                        eaq_zero=eaq['selection_accuracy'],coverage=eaq['decision_coverage'],
                        eaq_valid=eaq['selection_accuracy']*sel.sum()/valid if valid else None))
                rows.append(dict(model=model,span=ch,page=page,
                     valid_seeds=sum(v['eaq_valid'] is not None for v in vals),
                     **{k:np.mean([v[k] for v in vals if v[k] is not None])
                        if any(v[k] is not None for v in vals) else None for k in vals[0]}))
    save('retention_and_validity_pages',rows)
    agg = []
    for model,ch in sorted({(r['model'],r['span']) for r in rows}):
        group = [r for r in rows if r['model']==model and r['span']==ch]
        agg.append(dict(model=model,span=ch,pages=len(group),valid_pages=sum(r['valid_seeds']>0 for r in group),
               valid_seeds=sum(r['valid_seeds'] for r in group),
               **{k:np.mean([r[k] for r in group if r[k] is not None]) for k in vals[0]}))
    save('retention_and_validity',agg)


if __name__=='__main__':
    carriers()
    real_pages()
    (OUT/'input_hashes.json').write_text(json.dumps(HASH,indent=2), encoding='utf8')
