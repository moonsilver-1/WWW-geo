from blind import root,out,rank
import numpy as np,json,csv
from sklearn.metrics import cohen_kappa_score
def unique(pairs):
    d=dict(pairs)
    assert len(d)==len(pairs)
    return d
def read(s):return json.loads((out/s).read_text('utf8'),object_pairs_hook=unique)
key=read('key.json')
ex=read('disclosed_items.json')
a,b=[read('labels_'+t+'_100.json') for t in 'AB']
assert set(ex)<=set(key)==set(a)==set(b) and len(key)==len(set(x['page'] for x in key.values()))==100
P={r['page']:r for r in map(json.loads,(root/'pages.jsonl').read_text('utf8').splitlines())}
cubes={}
for c in map(json.loads,(root/'qa_audit/final/cubes.jsonl').read_text().splitlines()):
    k=c['model'],c['page']
    assert k not in cubes
    cubes[k]=c
def show(v):return {-1:'insufficient',-2:'redundant'}.get(v[0],','.join('EV-'+str(i+1) for i in sorted(v)))
rows=[]
for h,x in key.items():
    active=x['active'];mask=x['state']
    assert mask==sum(32>>j for j in active)
    for v in [a[h],b[h]]:
        assert len(v)==len(set(v)) and (v in ([-1],[-2]) or v and set(v)<=set(active))
    if set(a[h])!=set(b[h]):
        rows.append([h,x['page'],P[x['page']]['question'],show(a[h]),show(b[h]),h in ex])
with (out/'differences.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['id','page','question','A','B','discussed']);w.writerows(rows)
result={}
for name,ks in [('all',list(key)),('undiscussed',[h for h in key if h not in ex])]:
    ok=[h for h in ks if -1 not in a[h]+b[h]]
    result[name]=v=dict(n=len(ks),agree=sum(set(a[h])==set(b[h]) for h in ks),both_sufficient=len(ok),both_insufficient=sum(a[h]==b[h]==[-1] for h in ks),kappa_answerability=cohen_kappa_score(*[[int(d[h]!=[-1]) for h in ks] for d in (a,b)]))
    for model in sorted(set(k[0] for k in cubes)):
        for span in ['whole','reference']:
            scores=[];hit=[];rand=[]
            for h in ok:
                x=key[h];m=x['state'];active=x['active']
                y=cubes[model,x['page']][span]
                assert len(y)==64 and np.isfinite(y).all()
                delta=np.array([y[m]-y[m^(32>>j)] for j in active])
                votes=np.array([int(j in a[h])+int(j in b[h]) for j in active])
                if np.ptp(delta) and np.ptp(votes):
                    scores.append(np.corrcoef(rank(delta),rank(votes))[0,1])
                if set(a[h])==set(b[h]) and max(votes)==2:
                    hit.append(np.mean(votes[delta==delta.max()]/2))
                    rand.append(np.mean(votes/2))
            ci=np.quantile(np.random.default_rng(4535).choice(scores,(20000,len(scores))).mean(1),[.025,.975])
            v[model+'_'+span]=dict(n=len(scores),rho=np.mean(scores),ci=ci.tolist(),consensus_n=len(hit),top_hit=np.mean(hit),chance=np.mean(rand))
print(json.dumps(result,indent=1))
(out/'human_review.json').write_text(json.dumps(result,indent=2))
