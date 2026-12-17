"""Exploratory comparisons. Shared field filter, fixed adapted ContextCite, no labels at selection."""
from crossfit_pairs import archive,base,csv,json,s,np,structure,score_answer,paired_bootstrap,combinations
from collections import defaultdict
from functools import lru_cache
from draft_anchor import norm
import sys
odd='--odd' in sys.argv
out=base/'qa_audit'/('local_pair_odd' if odd else 'local_pair_fit')
@lru_cache(None)
def plan(ids):
    tr=list(ids)
    size=s._BITS.sum(1)
    for_fit={}
    for center in [0,1/3,1/2]:
        a=2*(s._BITS-center)
        for weight in ['uniform','local']:
            w=np.ones(len(tr)) if weight=='uniform' else 2.**(-abs(size[tr]-2))
            for ratio in [0.125,0.5,1,0]:
                x=np.column_stack([a,ratio*a[:,s._I]*a[:,s._J]])
                xt=x[tr]
                avg=np.average(xt,axis=0,weights=w)
                z=xt-avg
                op=[]
                for alpha in [.01,.1,1,10,100]:
                    h=(x-avg)@np.linalg.solve((z.T*w)@z+alpha*np.eye(z.shape[1]),z.T*w)+w/w.sum()
                    op.append(h)
                h=np.array(op)
                for_fit[center,weight,ratio]=(h,1-np.diagonal(h[:,tr],axis1=1,axis2=2),w)
    return for_fit

def choose(q,blocks,r):
    form,link,risk=structure(q,blocks)
    zs=[z for z in combinations(range(6),2) if not any(form) or any(form[j] for j in z)]
    masks=[sum(32>>j for j in z) for z in zs]
    bonus=np.array([sum(2*link[j]-3*risk[j] for j in z if not form[j]) for z in zs]) if any(form) else 0
    states=tuple(r['states'])
    tr=list(states)
    assert len(set(states))==len(states)==32
    y=np.asarray(r['reference'])
    n=r['nref'] if odd else r['n_reference_tokens']
    lp=np.minimum(y*n,-np.finfo(float).eps)
    target=lp-np.log(-np.expm1(lp))
    preds={'cite':s._BITS@s._contextcite(y,np.array(states),n)[0]}
    for (center,weight,ratio),(h,denom,w) in plan(states).items():
        if ratio==0 and center!=0:continue
        v=h@target
        cv=np.average(((v[:,tr]-target)/denom)**2,axis=1,weights=w)
        preds[f'{center:.2f}_{weight}_{ratio}']=v[cv.argmin()]
    picks={}
    danger=np.array([sum(risk[j] for j in z if not form[j]) for z in zs])
    core=np.array([sum(32>>j for j in z if form[j]) for z in zs])
    anchored=np.array([any(form[j] and norm(r['draft']) in norm(blocks[j].get('text','')) for j in z) for z in zs])
    safe=np.where(danger==danger.min(),0.,-np.inf)
    relevance=np.array([sum(link[j] for j in z if not form[j]) for z in zs])
    draft=r['draft'].strip().rstrip('.').casefold()
    grounded=np.array([any(draft and draft in blocks[j].get('text','').casefold() for j in z if form[j]) for z in zs])
    for name,v in preds.items():
        p=(v-v.mean())/max(v[tr].std(),1.e-8)
        u=p[masks]
        pairscale=max(u.std(),1e-8)
        policies=[u,u+bonus,u+safe,u+safe+relevance,u+pairscale*bonus,
                  np.where(grounded,u+bonus,bonus-abs(u-p[[sum(32>>j for j in z if form[j]) for z in zs]])) if any(form) else u,
                  u+np.where(u>=u.max()-pairscale,bonus, -np.inf),
                  u+bonus-2*np.where((core>0)&~anchored,np.maximum(u-p[core],0),0),
                  u+safe+np.where(u+safe>=np.max(u+safe)-pairscale,relevance,-np.inf)]
        picks[name]=[int(np.argmax(np.round(val,9))) for val in policies]
    return zs,picks

def run():
    pages={p['page']:p for p in map(json.loads,(base/'pages.jsonl').read_text('utf8').splitlines())}
    grid=archive('smol_grid_audit.tgz','pair_grid')
    raw=archive('odd32_v1/smol_full.tgz','results/odd32_v1/smolvlm2_22b') if odd else archive('smol32fresh.tgz','fresh')
    assert set(raw)==set(grid)==set(pages) and len(grid)==1000
    out.mkdir(exist_ok=True)
    scores=defaultdict(list)
    with (out/'choices.jsonl').open('w') as f:
        for k in sorted(raw):
            r,p,g=raw[k],pages[k],grid[k]
            if not odd:assert r['revision']==g['revision'] and r['prompt_hash']==g['prompt']
            zs,picks=choose(p['question'],p['blocks'],r)
            assert list(map(list,zs))==g['masks']
            f.write(json.dumps(dict(page=k,indices=picks))+'\n')
            ys=[score_answer(v,p['aliases'],p['statement']) for v in g['answers']]
            for name,d in picks.items():
                for j,idx in enumerate(d):
                    scores[name,j].append([int(ys[idx][metric]) for metric in ['alias_hit','em']])
    with (out/'summary.csv').open('w',newline='') as h:
        w=csv.writer(h)
        w.writerow('fit rule hit cite wins losses pp lo hi em cite_em'.split())
        for (name,j),rows in scores.items():
            a=np.array(rows)
            b=np.array(scores['cite',j])
            diff=a[:,0]-b[:,0]
            ci=np.round(np.array(paired_bootstrap(diff))*100,3)
            rule=['field','linked','risk_filter','safe_link','pair_scale','guard','near_tie','original_guard','safe_near'][j]
            row=[name,rule,a[:,0].sum(),b[:,0].sum(),sum(diff>0),sum(diff<0),diff.sum()/10,*ci,a[:,1].sum(),b[:,1].sum()]
            w.writerow(row)
            if diff.sum()>=10 or name=='0.00_uniform_0.125':print(*row)
if __name__=='__main__':run()
