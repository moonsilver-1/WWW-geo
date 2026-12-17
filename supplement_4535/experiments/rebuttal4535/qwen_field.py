from crossfit_pairs import base,archive,json,csv,np,s,structure,combinations,score_answer,paired_bootstrap
from sklearn.linear_model import RidgeCV,Lasso
folder=base/'qa_audit/qwen_field'
folder.mkdir(exist_ok=True)
pages={p['page']:p for p in map(json.loads,(base/'pages.jsonl').read_text('utf8').splitlines())}
raw=archive('odd32_v1/odd_qwen_audit.tgz','results/odd32_v1/qwen3vl8b')
assert set(raw)==set(pages) and len(raw)==1000
x=2*s._BITS
design=np.column_stack([x,.125*x[:,s._I]*x[:,s._J]])
todo={}
choices={}
for k,r in sorted(raw.items()):
    p=pages[k]
    f=structure(p['question'],p['blocks'])[0]
    zs=[list(z) for z in combinations(range(6),2) if not any(f) or any(f[j] for j in z)]
    ids=[sum(32>>j for j in z) for z in zs]
    tr=r['states']
    assert len(set(tr))==32 and not set(tr)&set(ids)
    lp=np.minimum(np.array(r['reference'])*r['nref'],-np.finfo(float).eps)
    y=lp-np.log(-np.expm1(lp))
    pair=RidgeCV(alphas=[.01,.1,1,10,100]).fit(design[tr],y).predict(design)
    cite=Lasso(alpha=.01,max_iter=10000,tol=1e-10).fit(s._BITS[tr],y).predict(s._BITS)
    picks=[zs[int(np.argmax(((v[ids]-v.mean())/max(v[tr].std(),1e-8)).round(9)))] for v in [pair,cite]]
    choices[k]=picks
    for z in picks:
        if z not in r['masks'].values():
            a=todo.setdefault(k,dict(masks=[],revision=r['revision']))
            if z not in a['masks']:a['masks'].append(z)
(folder/'todo.json').write_text(json.dumps(todo))
print(len(todo),sum(len(v['masks']) for v in todo.values()),sum(i!=j for i,j in choices.values()))
if not (folder/'fill.jsonl').exists():quit()
extra={v['page']:v for v in map(json.loads,(folder/'fill.jsonl').read_text().splitlines())}
assert set(extra)==set(todo)
rows=[]
for k,zs in choices.items():
    r,p=raw[k],pages[k]
    cache={tuple(z):r['answers'][m] for m,z in r['masks'].items()}
    if k in extra:
        v=extra[k]
        assert v['masks']==todo[k]['masks'] and len(v['answers'])==len(v['masks'])
        cache.update(zip(map(tuple,v['masks']),v['answers']))
    rows.append([k,*zs,*[int(score_answer(cache[tuple(z)],p['aliases'],p['statement'])['alias_hit']) for z in zs]])
with (folder/'paired.csv').open('w',encoding='utf8',newline='') as h:
    w=csv.writer(h)
    w.writerow(['page','pair_mask','cite_mask','pair_hit','cite_hit'])
    w.writerows(rows)
d=[r[-2]-r[-1] for r in rows]
print(sum(r[-2] for r in rows),sum(r[-1] for r in rows),d.count(1),d.count(-1),paired_bootstrap(d))
