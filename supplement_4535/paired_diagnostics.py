"""CPU-only diagnostics on saved, frozen measurements. No tuning on QA hits."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import csv,gzip,json,sys,re
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from itertools import combinations
from collections import defaultdict
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'experiments/rebuttal4535'))
from score_qa import score_answer,paired_bootstrap,write_csv,TAGS
import selectors_qa as s
data=root/'results/rebuttal4535'
dest=root/'results/paired_diagnostics'
dest.mkdir(exist_ok=True)
def lines(p):return map(json.loads,(data/p).read_text('utf8').splitlines())
def contrast(d):
    lo,hi=paired_bootstrap(d)
    return dict(diff_pp=100*np.mean(d),lo_pp=100*lo,hi_pp=100*hi)
def carriers():
    # Both credit fields use the full 64-state report. Only ridge uses 32 queries.
    M=(np.eye(64)[s._PLUS]-np.eye(64)[s._MINUS]).reshape(-1,64)/2
    inv=np.linalg.pinv(M,rcond=1e-12)
    rows=[]
    def curl(h):
        return sum(np.mean((s._effects(h[:,i])[:,j]-s._effects(h[:,j])[:,i])**2) for i,j in combinations(range(6),2))
    for reader in ['qwen3b','internvl3-2b']:
        records=defaultdict(dict)
        with gzip.open(root/f'replay_inputs/results/carrier_fact_control/carrier_{reader}.jsonl.gz','rt',encoding='utf8') as f:
            for r in map(json.loads,f):
                assert r['parse_ok']
                records[r['task'],r['rep']][tuple(r['state'])]=r
        for (task,rep),lookup in sorted(records.items()):
            ordered=[lookup[tuple(x)] for x in s._X]
            y=np.array([r['A_j'] for r in ordered])
            p=np.array([r['p'] for r in ordered])
            h=p[s._PLUS,np.arange(6)]
            g=(M@(inv@h.ravel())).reshape(64,6)
            assert curl(g)<1e-18
            d=s._effects(y)
            def best(v):
                t=np.where(s._BITS>0,v,-np.inf)
                return t>=t.max(1,keepdims=True)-1e-10
            valid=(s._BITS.sum(1)>=2)&(np.where(s._BITS>0,d,-np.inf).max(1)>1e-12)
            truth=best(d)
            def hit(v,sel):
                w=best(v)[sel]
                return ((truth[sel]&w).sum(1)/w.sum(1)).mean()
            acc=[]
            for seed in range(20):
                ids=tuple(s.train_states(32,seed))
                sel=valid.copy();sel[list(ids)]=False
                fitted=[s._ridge(y[list(ids)],ids,j)[0] for j in (1,2)]
                acc.append([hit(v,sel) for v in [h,g,*fitted]])
            raw,proj,add,pair=np.mean(acc,0)
            rows.append(dict(reader=reader,task=task,carrier=rep,eligible=int(sum(valid)),raw=raw,projected=proj,
               path_change_pp=100*(proj-raw),additive=add,pairwise=pair,pair_change_pp=100*(pair-add),
               raw_curl=curl(h),projected_curl=curl(g)))
    checks={(r['reader'],r['task'],r['carrier']):r for r in csv.DictReader((root/'rebuttal_4535/checks/carrier_detail.csv').open())}
    assert len(rows)==len(checks)==16
    for r in rows:
        c=checks[r['reader'],r['task'],r['carrier']]
        assert abs(r['pair_change_pp']-float(c['gain_pp']))<1e-7
    write_csv(dest/'carrier_detail.csv',rows)
    means=[]
    for rep in ('chart','text','table','info'):
        x=[r for r in rows if r['carrier']==rep]
        means.append(dict(carrier=rep,n=len(x),**{k:np.mean([z[k] for z in x]) for k in list(rows[0])[4:]}))
    write_csv(dest/'carrier_summary.csv',means)
def qa():
    pages={p['page']:p for p in lines('pages.jsonl')}
    cubes={(r['model'],r['page']):r for r in lines('qa_audit/final/cubes.jsonl')}
    out=[];citation=[];agreement=[]
    for name in ['qa_audit/final/qa.jsonl','qa_audit/intern_final/qa.jsonl']:
        for r in lines(name):
            model,k=r['model'],r['page']
            p=pages[k]
            assert len(set(r['states']))==32
            scores={m:score_answer(a,p['aliases'],p['statement']) for m,a in r['answers'].items()}
            agreement.append(dict(model=model,page=k,**{m:scores['full'][m] for m in ('strict_equal','equal_after_tag_strip','alias_hit','em')}))
            for m in ['pairwise_1','pairwise_2','contextcite_1','contextcite_2','additive_1','additive_2','kernelshap_1','kernelshap_2','random_1','random_2']:
                out.append(dict(model=model,page=k,method=m,hit=scores[m]['alias_hit'],full=scores['full']['alias_hit'],em=scores[m]['em'],full_em=scores['full']['em']))
            if (model,k) not in cubes:continue
            # Input tags 1..6 follow the original six-block order. First bracketed EV tag only.
            tag=TAGS.search(r['answers']['full'])
            idx=int(re.search(r'\d+',tag.group()).group())-1 if tag else -1
            for span in ('whole','reference'):
                y=np.array(cubes[model,k][span])
                delta=y[63]-y[63-s._WEIGHTS]
                if delta.max()<=2e-12:continue
                win=delta>=delta.max()-2e-10
                row=dict(model=model,page=k,span=span,valid=int(0<=idx<6),citation=int(0<=idx<6 and win[idx]),random=win.mean())
                for m in ['pairwise','contextcite','additive','kernelshap']:
                    row[m]=int(win[r['selection'][m]['top1'][0]])
                citation.append(row)
    def groups(rows,*keys):
        buckets=defaultdict(list)
        for r in rows:buckets[tuple(r[key] for key in keys)].append(r)
        for k,v in sorted(buckets.items()):
            assert len({r['page'] for r in v})==len(v)
            yield dict(zip(keys,k)),v
    cost=[]
    for label,rows in groups(out,'model','method'):
        assert len(rows)==1000
        k=int(label['method'][-1])
        random=label['method'].startswith('random')
        for a,b in [('hit','full'),('em','full_em')]:
            d=np.array([r[a]-r[b] for r in rows])
            cost.append(dict(**label,metric=a,n=len(rows),blocks=k,full_blocks=6,scored_configs=0 if random else 32,
                generations=1 if random else 2,full_scored_configs=0,full_generations=1,
                selected_hits=sum(r[a] for r in rows),full_hits=sum(r[b] for r in rows),
                wins=int(sum(d>0)),losses=int(sum(d<0)),**contrast(d)))
    write_csv(dest/'vs_full.csv',cost)
    write_csv(dest/'agreement.csv',[dict(**lab,n=len(rs),**{k:sum(x[k] for x in rs) for k in list(rs[0])[2:]}) for lab,rs in groups(agreement,'model')])
    write_csv(dest/'citation_pages.csv',citation)
    cr=[]
    for lab,rows in groups(citation,'model','span'):
        for sub in ['all_eligible','valid_only']:
            z=[r for r in rows if r['valid'] or sub=='all_eligible']
            if not z:continue
            means={m:np.mean([r[m] for r in z]) for m in list(z[0])[3:]}
            cr.append(dict(**lab,subset=sub,n=len(z),**means,**contrast(np.array([r['pairwise']-r['citation'] for r in z]))))
    write_csv(dest/'citation.csv',cr)
def associations():
    results=[]
    for span in ['whole','reference']:
        rows=list(csv.DictReader((data/'capacity_expanded'/span/'pages.csv').open()))
        for model in sorted(set(r['model'] for r in rows)):
            rs=[r for r in rows if r['model']==model]
            assert len(rs)==len({r['page'] for r in rs})==964
            col=lambda k:np.array([float(r[k]) for r in rs])
            pair_energy=col('omission_1')-col('omission_2')
            for pred,x in [('order_ge2_energy',col('omission_1')),('order2_energy',pair_energy)]:
                for metric,y in [('additive_error',1-col('order1')),('gain',col('order2')-col('order1'))]:
                    results.append(dict(model=model,span=span,n=len(rs),predictor=pred,outcome=metric,spearman=spearmanr(x,y)[0]))
    write_csv(dest/'associations.csv',results)
def matched():
    from rebuttal_4535.selection import recheck as old
    saved=list(lines('qa_audit/final/cubes.jsonl'))
    results=[]
    for span in ['whole','reference']:
        control={(r['model'],r['page']):r for r in csv.DictReader((data/'capacity_expanded'/span/'pages.csv').open())}
        for model in sorted({r['model'] for r in saved}):
            records=sorted([r for r in saved if r['model']==model],key=lambda r:r['page'])
            Y=np.array([r[span] for r in records])
            truth=old.flip(Y)
            mask=(np.where(old.MASK,truth,-np.inf).max(axis=2)>1e-12)&(old.MASK.sum(axis=1)>=2)
            beta=Y@old.W/64
            energy=(beta**2@old.ORDER)
            for order in (1,2,3):
                columns=(old.ORDER>0)&(old.ORDER<=order)
                D=old.W[:,columns]
                coefs=[];hits=[]
                for seed in range(20):
                    tr=np.array(s.train_states(32,seed))
                    pred,coef,df=old.solve(D,Y,tr,None)
                    np.testing.assert_allclose(df,6,atol=1e-9)
                    test=mask.copy()
                    test[:,tr]=False
                    hits.append(old.score(old.flip(pred[0]),truth,test))
                    coefs.append(coef[0])
                avg=np.mean(hits,axis=0)
                np.testing.assert_allclose(avg,[float(control[model,r['page']]['df6_order'+str(order)]) for r in records],atol=1e-10)
                variance=np.var(coefs,axis=0,ddof=1)
                est=np.mean(((np.array(coefs)-beta[:,columns])**2)@old.ORDER[columns],axis=0)/energy
                omit=(beta[:,~columns]**2)@old.ORDER[~columns]/energy
                results.append(dict(model=model,span=span,order=order,n=len(records),effective_df=6,
                    accuracy=avg.mean(),mean_slope_variance=variance.mean(),
                    normalized_variance=(variance.sum(axis=1)/Y.var(axis=1)).mean(),
                    estimation=est.mean(),omitted=omit.mean(),total=(est+omit).mean()))
    write_csv(dest/'matched_variance.csv',results)
if __name__=='__main__':
    carriers();qa();associations();matched()
