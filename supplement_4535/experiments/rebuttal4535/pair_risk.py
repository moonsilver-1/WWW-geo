"""Exploratory interaction-risk ablation on the saved 32-state sample."""
from pair_eval import *
from definition_form import structure
import selectors_qa as s
from itertools import combinations
from draft_anchor import norm
def select(p,r):
    form,link,risk=structure(p['question'],p['blocks'])
    y=np.array(r['reference']);ids=tuple(r['states'])
    _,pa,_=s._ridge(y,ids,2)
    _,ad,_=s._ridge(y,ids,1)
    co,_,_=s._contextcite(y,np.asarray(ids),r['n_reference_tokens'])
    pr=pa.mean()+s._X@(s._X.T@pa/64)
    zs=[z for z in combinations(range(6),2) if not any(form) or any(form[t] for t in z)]
    pos=[sum(32>>i for i in z) for z in zs]
    context=np.array([sum(2*link[j]-3*risk[j] for j in z if not form[j]) for z in zs])
    out={}
    def standard(x):
        return (x-x.mean())/max(x.std(),1e-8)
    for label,pred in [('pair',pa),('projected',pr),('linear',ad),('cite',s._BITS@co)]:
        # Exact maximum variation of a block's predicted marginal over backgrounds.
        variation=[]
        for i in range(6):
            bit=32>>i
            off=np.arange(64)[np.arange(64)&bit==0]
            variation.append(np.ptp(pred[off+bit]-pred[off]))
        widths=np.array([sum(variation[j] for j in z if not form[j]) for z in zs])
        widths[widths<1e-9]=0
        by_pair=np.array([sum(variation[j] for j in z) for z in zs])
        by_pair[by_pair<1e-9]=0
        base=pred[pos]/max(1e-8,pred[[i for i in range(64) if i.bit_count()==2]].std())
        for mode,sens in [('secondary',widths),('both',by_pair)]:
            # A minimax choice followed by the original support rule on ties.
            # A purely additive predictor has exactly zero variation.
            rank=base+(context if any(form) else 0)
            out[mode+'_'+label]=zs[max(range(len(zs)),key=lambda i:(-round(float(sens[i]),8),rank[i]))]
            out['scaled_'+mode+'_'+label]=zs[np.argmax(rank-standard(sens))]
    return out
if __name__=='__main__':
    P={digest(p['page']):p for p in map(json.loads,open('offline/pages.jsonl'))}
    rows=[]
    for h,p in pages.items():
        r=json.loads((root/'fresh'/(h+'.json')).read_text())
        picks=select(p,r)
        g=json.loads((grid/(h+'.json')).read_text())
        hits={tuple(z):score_answer(v,P[h]['aliases'],P[h]['statement'])['alias_hit'] for z,v in zip(g['masks'],g['answers'])}
        rows.append({k:hits[z] for k,z in picks.items()})
    with (d/'risk.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['rule','pair','projected','linear','cite'])
        for key in rows[0]:
            if key.endswith('_pair'):
                line=[key[:-5]]+[sum(r[key[:-4]+m] for r in rows) for m in ('pair','projected','linear','cite')]
                w.writerow(line);print(line)
