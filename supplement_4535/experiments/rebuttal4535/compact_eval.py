"""Evaluate only after choosing a mask. Freeze split and hash before test."""
from pathlib import Path
import csv,json,sys,time
import numpy as np
from compact_selector import pick
from draft_anchor import digest,root,out
from score_qa import score_answer,paired_bootstrap
dest=root/'compact_v1'
dest.mkdir(exist_ok=True)
P={digest(p['page']):p for p in map(json.loads,open('data964/inputs.jsonl'))}
split=json.load(open(out/'split.json'))
order=sorted(h for h,p in P.items() if p['cohort']=='new964')
assert len(order)==964 and split['test']==order[700:] and split['dev']==order[600:700]
freeze=dict(code=digest(Path('src/compact_selector.py').read_text()),evaluation=digest(Path(__file__).read_text()),test=order[700:],primary='compact_2 vs contextciteRef_2 alias_hit',secondary='Top1, shared pool linear, linear only, original retained subset, full evidence')
def one(h):
    p=P[h]
    r=json.load(open(root/'fresh'/(h+'.json')))
    assert r['page']==p['page'] and r['track']=='fresh'
    masks=pick(p,r['draft'],r['states'],r['reference'],r['n_reference_tokens'],r['policies'])
    cache={}
    for m,mask in r['policies'].items():
        assert cache.setdefault(tuple(mask),r['answers'][m])==r['answers'][m]
    for m in ('retainRef','contextciteRef','contextcite','retain'):
        for k in ('_1','_2'):masks[m+k]=r['policies'][m+k]
    masks['full']=r['policies']['full']
    return dict(page=p['page'],masks=masks,answers={m:cache[tuple(z)] for m,z in masks.items()},prompt=r['prompt_hash'])
def evaluate(group,ids):
    records=[one(h) for h in ids]
    assert len({r['prompt'] for r in records})==1
    pages={p['page']:p for p in map(json.loads,open('offline/pages.jsonl'))}
    scores=[]
    for r in records:
        p=pages[r['page']]
        scores.append({m:score_answer(a,p['aliases'],p['statement']) for m,a in r['answers'].items()})
    rows=[]
    for k in ('_1','_2'):
        for method in ['compact','linear_shared','linear_only','pair_only','unblended']:
            for ctrl in (['contextciteRef','retainRef','linear_shared','linear_only','contextcite','full'] if method=='compact' else ['contextciteRef']):
                m=method+k;b=ctrl+k if ctrl!='full' else ctrl
                x,y=np.array([(s[m]['alias_hit'],s[b]['alias_hit']) for s in scores],int).T
                z=x-y
                lo,hi=paired_bootstrap(z)
                rows.append(dict(method=m,control=b,n=len(ids),hits=x.sum(),baseline=y.sum(),wins=sum(z>0),losses=sum(z<0),delta_pp=round(100*z.mean(),3),lo_pp=round(100*lo,3),hi_pp=round(100*hi,3),em=sum(s[m]['em'] for s in scores),control_em=sum(s[b]['em'] for s in scores),refusals=sum(s[m]['abstain'] for s in scores),control_refusals=sum(s[b]['abstain'] for s in scores)))
    (dest/(group+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in records))
    path=dest/(group+'.csv')
    with path.with_suffix('.tmp').open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    path.with_suffix('.tmp').replace(path)
    print(time.ctime(),group,len(ids),flush=True)
if sys.argv[1]=='dev':
    assert not (dest/'freeze.json').exists()
    evaluate('development',[h for h in order[:700] if (root/'fresh'/(h+'.json')).exists()])
else:
    path=dest/'freeze.json'
    if not path.exists():
        assert not any((root/'fresh'/(h+'.json')).exists() for h in split['test'])
        path.write_text(json.dumps(freeze))
    assert json.loads(path.read_text())==freeze
    for i in range(1440):
        available={p.stem for p in (root/'fresh').glob('*.json')}
        for g,ids in [('test',split['test']),('new964',order),('all',sorted(P))]:
            if set(ids)<=available and not (dest/(g+'.csv')).exists():evaluate(g,ids)
        if (dest/'all.csv').exists():break
        if i%10==0:print(time.ctime(),'waiting',len(available),flush=True)
        time.sleep(60)
