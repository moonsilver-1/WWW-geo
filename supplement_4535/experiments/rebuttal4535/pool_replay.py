"""Replay Top-2 decisions on the original tagged-response QA archive.

Candidate proposals are fixed to the four archived nonrandom Top-2 picks.
Neither the decoded strings nor the scoring labels enter rank(). Both rerankers
share the proposal pool, training scores, scale, field rules and tie breaker.
"""
from collections import Counter
from pathlib import Path
import csv
import hashlib
import json
import os
import re

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import selectors_qa as qa
from definition_form import structure
from score_qa import TAGS, score_answer, paired_bootstrap

BASE = Path(__file__).resolve().parents[2] / "results" / "rebuttal4535"
RUNS = BASE / "qa_audit" / "final" / "qa.jsonl"
PAGES = BASE / "pages.jsonl"
OUT = BASE / "pool_replay"
MODELS = ("qwen3vl8b", "smolvlm2_22b")
METHODS = ("contextcite", "additive", "pairwise", "kernelshap")
IDS = tuple(qa.train_states())


def sha(msg):
    return hashlib.sha256(msg.encode()).hexdigest()


def verify(r):
    """Reconstruct the original whole-span proposals before inspecting outputs."""
    assert r['states'] == list(IDS)
    seed = int(sha(r['page'])[:16], 16)
    fits = qa.select_evidence(r['whole'], r['n_response_tokens'], tie_seed=seed)
    assert set(fits) == set(r['selection']) == set(METHODS) | {'random'}
    assert set(r['answers']) == {'full'} | {m+'_'+k for m in fits for k in '12'}
    assert all(isinstance(x, str) for x in r['answers'].values())
    cache = {}
    for m, fit in fits.items():
        for k in (1, 2):
            z = fit['top'+str(k)]
            assert z == r['selection'][m]['top'+str(k)]
            mask = tuple(sorted(z))
            assert len(set(mask)) == k
            ans = r['answers'][m+'_'+str(k)]
            assert cache.setdefault(mask, ans) == ans
    assert len(cache)+1 == r['decodes']
    pool = sorted({tuple(sorted(fits[m]['top2'])) for m in METHODS})
    assert 1 <= len(pool) <= len(METHODS)
    return pool, {z:cache[z] for z in pool}


def rank(question, blocks, page, reference, pool):
    """Reference is the 32-vector for the model draft tokens, never the gold."""
    y = np.asarray(reference, dtype=float)
    assert y.shape == (32,) and np.all(np.isfinite(y)) and y.max() <= 0
    _, pair, alpha = qa._ridge(y, IDS, 2)
    projected = pair.mean() + qa._X @ (qa._X.T @ pair / 64.)
    np.testing.assert_allclose(qa._X.T @ (pair-projected), 0., atol=1e-9)
    form, link, risk = structure(question, blocks)
    has_field = [max(form[i] for i in z) for z in pool]
    allowed = [z for z, valid in zip(pool, has_field) if valid == max(has_field)]
    # Match the original no-field fallback. When a form exists but none of
    # the proposals contains it, apply the context terms to all proposals.
    context = np.array([sum(2*link[i]-3*risk[i] for i in z if not form[i])
                        if any(form) else 0. for z in allowed])
    ids = [sum(32 >> j for j in z) for z in allowed]
    scale = max(y.std(), 1e-8)
    choices = {}
    for label, pred in [('pair', pair), ('main', projected)]:
        scores = pred[ids] / scale + context
        winners = [z for z, value in zip(allowed,scores) if value >= scores.max()-qa._TOL]
        choices[label] = min(winners, key=lambda z:sha(page+'|'+str(z)))
    return choices, len(allowed), max(has_field), alpha


def evaluate(r, p):
    assert (r['page'],r['cohort'],r['group']) == (p['page'],p['cohort'],p['group'])
    pool, archive = verify(r)
    choices, n_eligible, has_field, alpha = rank(
        p['question'], p['blocks'], p['page'], r['reference'], pool)
    rec = dict(model=r['model'],page=r['page'],cohort=r['cohort'],group=r['group'],
               pool_size=len(pool),eligible=n_eligible,has_field=has_field,alpha=alpha,
               mask_diff=int(choices['pair'] != choices['main']),
               answer_diff=int(archive[choices['pair']] != archive[choices['main']]),
               draft_has_tag=int(bool(TAGS.search(r['draft']))))
    for name, z in choices.items():
        answer = archive[z]
        score = score_answer(answer,p['aliases'],p['statement'])
        rec[name+'_mask'] = '-'.join(map(str,z))
        rec[name+'_hit'] = score['alias_hit']
        rec[name+'_em'] = score['em']
        rec[name+'_abstain'] = score['abstain']
        rec[name+'_invalid'] = int(bool(re.fullmatch(
            r'(\((?:text|image|caption)\))?[\s:.-]*', TAGS.sub(' ',answer).strip(), re.I)))
    return rec


def summary(rows, model, scope):
    rr = [r for r in rows if r['model']==model and (scope=='all' or r['cohort']==scope)]
    row = dict(model=model,scope=scope,n=len(rr))
    for key in ('pool_size','eligible'):
        for i in range(1,5):
            row[key+'_'+str(i)] = sum(r[key]==i for r in rr)
    for key in ('mask_diff','answer_diff','draft_has_tag','pair_invalid','main_invalid',
                'pair_abstain','main_abstain'):
        row[key] = sum(r[key] for r in rr)
    for metric in ['hit','em']:
        x,y = np.array([[r[m+'_'+metric] for m in ['pair','main']] for r in rr],int).T
        z = x-y
        lo,hi = paired_bootstrap(z)
        for key, value in dict(pair=x.sum(),main=y.sum(),wins=(z>0).sum(),
                               losses=(z<0).sum(),gain_pp=100*z.mean(),lo=100*lo,hi=100*hi).items():
            row[metric+'_'+key] = value
    return row


def dump(name, data):
    with (OUT/name).open('w',newline='',encoding='utf8') as f:
        w = csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)


def main():
    pages = [json.loads(line) for line in PAGES.read_text(encoding='utf8').splitlines()]
    by_page = {p['page']:p for p in pages}
    assert len(pages)==len(by_page)==1000
    assert Counter(p['cohort'] for p in pages)=={'new964':964,'wiki12':12,'official24':24}
    runs = [json.loads(line) for line in RUNS.read_text(encoding='utf8').splitlines()]
    assert len(runs)==2000
    assert {(r['model'],r['page']) for r in runs}=={(m,p) for m in MODELS for p in by_page}
    rows = [evaluate(r,by_page[r['page']]) for r in sorted(runs,key=lambda r:(r['model'],r['page']))]
    stats = [summary(rows,m,c) for m in MODELS for c in ('all','new964','wiki12','official24')]
    OUT.mkdir(exist_ok=True,parents=True)
    dump('by_page.csv',rows)
    dump('summary.csv',stats)
    files = (PAGES,RUNS,Path(__file__),Path(qa.__file__),Path(__file__).with_name('definition_form.py'),
             Path(__file__).with_name('score_qa.py'))
    protocol = dict(
        experiment="Post hoc, old EV-tag QA generation. No new model calls.",
        proposal="Union of four archived whole-span Top-2 masks, deduplicated within page and reader.",
        methods=METHODS, excluded="Random, singletons and all-evidence answers.",
        verification="Recomputed all Top-1 and Top-2 proposals, including random. Checked decode counts and identical outputs for equal masks. Singleton masks cannot be independently linked to prompt logs.",
        comparison="Pairwise ridge on generated draft tokens vs projection of the same fitted cube onto the intercept and main effects.",
        constraints="Use a recognized field when present in the pool. Both arms use identical field/context terms and the same SD of 32 training scores. No context term if no field recognized on page.",
        tiebreak="Minimum SHA256 of page and sorted mask among tied predictions at tolerance 1e-10.",
        endpoint="Alias hit for decoded answer text. EM is token-normalized exact matching. Blank, tag or header-only strings are counted as invalid diagnostics. No exclusions.",
        inference="20,000 paired page resamples, seed 20261008. Pointwise 95% percentile intervals. Restriction to archived candidates can force agreement.",
        files={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf8')
    for row in stats:
        if row['scope']=='all':print(row)


if __name__=='__main__':
    main()
