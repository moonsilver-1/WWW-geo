from crossfit_pairs import archive,base,np,json,structure,combinations,score_answer
from sklearn.linear_model import Lasso,RidgeCV
from scipy.stats import binomtest
from collections import Counter
from pathlib import Path
import csv
folder=base/'qa_audit/local_pair_fit'
raw=archive('smol32fresh.tgz','fresh')
grid=archive('smol_grid_audit.tgz','pair_grid')
pages={p['page']:p for p in map(json.loads,(base/'pages.jsonl').read_text('utf8').splitlines())}
choices=[json.loads(l) for l in (folder/'choices.jsonl').read_text().splitlines()]
assert len(choices)==len(set(x['page'] for x in choices))==1000
bits=np.array([list(map(int,format(i,'06b'))) for i in range(64)],float)
design={}
for name,c,r in [('0.00_uniform_0.125',0,.125),('0.33_uniform_1',1/3,1)]:
    x=2*(bits-c)
    design[name]=np.column_stack([x]+[r*x[:,i]*x[:,j] for i,j in combinations(range(6),2)])
counts=Counter()
results=[]
for item in choices:
    k=item['page']
    p,g,a=pages[k],grid[k],raw[k]
    tr=a['states']
    lp=np.minimum(np.array(a['reference'])*a['n_reference_tokens'],-np.finfo(float).eps)
    target=lp-np.log(-np.expm1(lp))
    form,link,risk=structure(p['question'],p['blocks'])
    ids=[sum(32>>j for j in z) for z in g['masks']]
    pred={'cite':Lasso(alpha=.01,tol=1e-10,max_iter=10000).fit(bits[tr],target).predict(bits)}
    for name,x in design.items():
        pred[name]=RidgeCV(alphas=[.01,.1,1,10,100]).fit(x[tr],target).predict(x)
    row={'page':k}
    for name,y in pred.items():
        u=(y[ids]-y.mean())/max(y[tr].std(),1e-8)
        i=int(np.argmax(u.round(9)))
        counts[name]+=int(i!=item['indices'][name][0])
        res=score_answer(g['answers'][i],p['aliases'],p['statement'])
        row[name]=int(res['alias_hit'])
        row[name+'_em']=int(res['em'])
        row[name+'_mask']=ids[i]
    results.append(row)
print('selection mismatches',counts)
with (folder/'independent_check.csv').open('w',newline='',encoding='utf8') as f:
    w=csv.DictWriter(f,fieldnames=list(results[0]))
    w.writeheader();w.writerows(results)
for name in design:
    d=np.array([r[name]-r['cite'] for r in results])
    print(name,sum(d>0),sum(d<0),binomtest(int(sum(d>0)),int(sum(d!=0))).pvalue)
assert not sum(counts.values())
