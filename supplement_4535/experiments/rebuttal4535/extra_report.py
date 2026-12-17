"""Paired sensitivity checks for reference wording, held-out decisions, and generated answers."""
import sys,time,json,csv
from pathlib import Path
from itertools import combinations
import numpy as np
from selectors_qa import _ridge_operators
from score_qa import score_answer
def trials(y,nt,budget):
    n=len(y); m=n.bit_length()-1
    ids=np.arange(n); w=1<<np.arange(m-1,-1,-1)
    bits=((ids[:,None]&w)>0).astype(float)
    signed=bits*2-1
    pair=np.stack([signed[:,i]*signed[:,j] for i,j in combinations(range(m),2)],1)
    plus=ids[:,None]|w;minus=ids[:,None]&~w
    def effects(a):return (a[plus]-a[minus])/2
    truth=effects(y)
    best=np.where(bits,truth,-np.inf).max(1)
    keep=(bits.sum(1)>=2)&(best>1e-12)
    decisions=[]
    for seed in range(20):
        train=np.r_[0,np.sort(np.random.default_rng(seed).choice(ids[1:-1],budget-2,replace=False)),n-1]
        test=keep.copy();test[train]=False
        if not test.any():continue
        def acc(s):
            s=np.where(bits,s,-np.inf)
            chosen=s>=s.max(1,keepdims=True)-1e-10
            hit=truth>=best[:,None]-1e-10
            return ((chosen&hit).sum(1)/chosen.sum(1))[test].mean()
        def ridge(x):
            losses=np.zeros(4)
            for va in np.array_split(np.random.RandomState(20261008).permutation(budget),4):
                tr=np.setdiff1d(np.arange(budget),va)
                pred=_ridge_operators(x,train[tr],train[va])@(y[train[tr]]-y[0])
                losses+=((pred-(y[train[va]]-y[0]))**2).mean(1)
            fit=_ridge_operators(x,train,ids)[losses.argmin()]@(y[train]-y[0])
            return acc(effects(fit))
        x=bits[train];x=x-x.mean(0)
        u=np.minimum(y[train]*nt,-np.finfo(float).eps)
        z=u-np.log(-np.expm1(u));z-=z.mean()
        gram=x.T@x;rhs=x.T@z
        coef=np.zeros(m);penalty=.01*budget
        for _ in range(20000):
            last=coef.copy()
            for j in range(m):
                v=rhs[j]-gram[j]@coef+gram[j,j]*coef[j]
                coef[j]=np.sign(v)*max(0,abs(v)-penalty)/gram[j,j]
            if abs(coef-last).max()<1e-12:break
        else:raise ArithmeticError('lasso did not converge')
        decisions.append([ridge(np.c_[signed,pair]),ridge(signed),acc(coef),acc(np.zeros(m))])
    return np.mean(decisions,0) if decisions else np.full(4,np.nan)
def read(task,k):
    return {r['page']:r for r in (json.loads(f.read_text()) for f in (Path('results')/task/k).glob('*.json'))}
def interval(x):
    x=np.array(x,float);x=x[np.isfinite(x)]
    if not len(x):return [0,None,None,None]
    rng=np.random.default_rng(4535)
    boots=np.concatenate([rng.choice(x,(500,len(x))).mean(1) for _ in range(40)])
    return [len(x),float(x.mean()),*np.quantile(boots,[.025,.975])]
def run(k,pages,out):
    import collections
    metrics=collections.defaultdict(list)
    def record(cohort,metric,x):metrics[cohort,metric].append(x)
    qa=read('qa',k);full=read('cubes',k)
    for p,r in read('drop',k).items():
        if p not in qa:continue
        item=pages[p];cohort=item['cohort']
        answers=r['answers']
        scored={m:score_answer(a,item['aliases'],item['statement']) for m,a in answers.items()}
        hits={m:a['alias_hit'] for m,a in scored.items()}
        record(cohort,'full_alias',hits['full'])
        record(cohort,'no_context_alias',hits['none'])
        record(cohort,'full_minus_none',hits['full']-hits['none'])
        record(cohort,'repeat_full_exact',answers['full']==qa[p]['answers']['full'])
        only=np.array([hits[f'only_{i}'] for i in range(6)])
        drop=np.array([hits[f'drop_{i}'] for i in range(6)])
        record(cohort,'any_singleton_hits',only.max())
        record(cohort,'mean_singleton_hits',only.mean())
        record(cohort,'full_minus_mean_drop',hits['full']-drop.mean())
        if hits['full'] and drop.min()==0:
            for m,v in qa[p]['selection'].items():
                record(cohort,'hit_lost_when_removed_'+m,1-drop[v['top1'][0]])
        if p in full and hits['full']:
            y=np.array(full[p]['whole'])
            delta=y[63]-y[63^(1<<np.arange(5,-1,-1))]
            if 0<drop.sum()<6:
                gap=delta[drop==0,None]-delta[drop==1]
                record(cohort,'loss_discrimination_auc',((gap>0)+.5*(gap==0)).mean())
    for task in ('short','eight'):
        for p,r in read(task,k).items():
            if p not in full:continue
            for b in ([16,32,48] if task=='short' else [32,48,64]):
                def measure(row):return trials(np.array(row['whole']),row['n_response_tokens'],b)
                values=measure(r)
                name=task+'_B'+str(b)
                for method,x in zip(['pair','linear','contextcite','random'],values):record(name,method,x)
                gain=values[0]-values[2]
                record(name,'pair_minus_cc',gain)
                record(name,'pair_minus_linear',values[0]-values[1])
                if b<64:
                    v=measure(full[p])
                    record(name,'original_pair_minus_cc',v[0]-v[2])
                    record(name,'change_in_gain',gain-(v[0]-v[2]))
    with (out/(k+'.csv')).open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['cohort','metric','pages','mean','lo','hi'])
        for key,v in sorted(metrics.items()):w.writerow([*key,*interval(v)])
if __name__=='__main__':
    out=Path('results')/sys.argv[1];out.mkdir(exist_ok=True)
    keys=['smolvlm2_22b','qwen3vl8b']
    if len(sys.argv)>2:
        for _ in range(1440):
            if all(len(list((Path('results')/t/k).glob('*.json')))==n for k in keys for t,n in [('drop',186),('short',150),('eight',100),('qa',1000),('cubes',964)]):break
            time.sleep(60)
    pages={r['page']:r for r in map(json.loads,Path('offline/pages.jsonl').read_text().splitlines())}
    for k in keys:
        print(time.ctime(),k)
        run(k,pages,out)
    print('done')
