"""Retrospective oracle repair analysis of frozen existing cubes; no inference.

Nearest-gradient repair P(h) uses credit only, then a separate oracle best
nonnegative shared scale and per-unit offsets is fitted to each full cube.
This tests the attainable value of this repair, not held-out selection.
"""
from pathlib import Path
import hashlib, json, csv, sys
import numpy as np
from scipy.optimize import lsq_linear

sys.path.insert(0, str(Path(__file__).resolve().parent))
import decomposition_audit_20261015 as base

ROOT=base.ROOT
OUT=ROOT/'results/www/repair_value_audit_20261016'
ARCHIVES=[(m,m,'initial') for m in base.MODELS]+[(m+'_multisite',m,'multisite') for m in ('qwen3vl8b','smolvlm2_22b')]
THRESH=1e-12

def bounded_fit(field,target):
    design=np.column_stack([field.reshape(-1),np.tile(np.eye(6),(64,1))])
    sol=lsq_linear(design,target.reshape(-1),bounds=([0]+[-np.inf]*6,[np.inf]*7),method='bvls',tol=1e-12)
    assert sol.success
    fitted=(design@sol.x).reshape(64,6)
    return base.norm2(fitted-target),fitted

def interval(v):
    v=np.asarray(v,dtype=float)
    if len(v)==0:return None
    rng=np.random.default_rng(20261016)
    means=v[rng.integers(0,len(v),size=(20000,len(v)))].mean(axis=1)
    return np.quantile(means,[.025,.975]).tolist()

def main():
    rows=[];coverage=[];hashes={}
    checks={k:0. for k in ('projection','factorization','raw_solver','repair_solver','recoverable_identity','old_audit_match')}
    old=json.loads((ROOT/'results/www/decomposition_audit_20261015.json').read_text(encoding='utf-8'))
    oldmap={(r['model'],r['page'],r['channel']):r for r in old['rows']}
    for archive,model,cohort in ARCHIVES:
        rawpath=ROOT/f'results/www/{archive}.jsonl'; valpath=ROOT/f'results/www/{archive}_validation.json'
        hashes[rawpath.relative_to(ROOT).as_posix()]=base.sha(rawpath)
        hashes[valpath.relative_to(ROOT).as_posix()]=base.sha(valpath)
        val=json.loads(valpath.read_text(encoding='utf-8'))
        assert val['passed'] and val['complete_cohort']
        assert val['source_sha256']==base.sha(rawpath)
        raw=[json.loads(l) for l in rawpath.read_text(encoding='utf-8').splitlines()]
        bykey={(r['page'],tuple(r['state'])):r for r in raw}
        assert len(bykey)==len(raw) and not any(r.get('error') for r in raw)
        for page in sorted({r['page'] for r in raw}):
            rr=[bykey[(page,s)] for s in base.STATES]
            valid=sum(r.get('parse_ok') is True for r in rr)
            cov={'archive':archive,'model':model,'cohort':cohort,'page':page,'split':rr[0]['split'],'valid_credit':valid,'complete':valid==64}
            coverage.append(cov)
            if valid!=64:continue
            credit=np.array([r['p'] for r in rr],dtype=float)
            h=np.column_stack([credit[base.PLUS[:,i],i] for i in range(6)])
            hc=h-h.mean(axis=0);H2=base.norm2(hc)
            v=base.incidence_projection(hc);v-=v.mean(axis=0)
            checks['projection']=max(checks['projection'],float(np.max(np.abs(v-base.walsh_projection(hc)))))
            V2=base.norm2(v);R=base.norm2(hc-v)
            for channel in ('A_j','A_reference'):
                d=base.gradient(np.array([r[channel] for r in rr],dtype=float))
                dc=d-d.mean(axis=0);T2=base.norm2(dc)
                r={**cov,'channel':channel,'H2':H2,'T2':T2,'V2':V2,'R':R,'varying':H2>THRESH and T2>THRESH}
                if not r['varying']:
                    rows.append(r);continue
                q=float(np.mean(np.sum(hc*dc,axis=1)));qp=max(0.,q)
                kappa=R/H2
                eta2=qp**2/(V2*T2) if V2>THRESH else 0.
                raw_explained=qp**2/(H2*T2)
                alpha=qp/H2;beta=qp/V2 if V2>THRESH else 0.
                g=d.mean(axis=0)+alpha*hc
                repaired=d.mean(axis=0)+beta*v
                raw_error=base.norm2(g-d)/T2
                repaired_error=base.norm2(repaired-d)/T2
                raw_s,_=bounded_fit(h,d);rep_s,_=bounded_fit(base.incidence_projection(h),d)
                checks['factorization']=max(checks['factorization'],abs(raw_explained-(1-kappa)*eta2))
                checks['raw_solver']=max(checks['raw_solver'],abs(raw_s/T2-raw_error))
                checks['repair_solver']=max(checks['repair_solver'],abs(rep_s/T2-repaired_error))
                checks['recoverable_identity']=max(checks['recoverable_identity'],abs(raw_error-repaired_error-kappa*eta2))
                assert -1e-8<=kappa<=1+1e-8 and -1e-8<=eta2<=1+1e-8 and repaired_error<=raw_error+1e-8
                if cohort=='initial':
                    prior=oldmap[(model,page,channel)]
                    checks['old_audit_match']=max(checks['old_audit_match'],abs(raw_error-prior['total_over_T2']))
                before=base.decisions(g,d);after=base.decisions(repaired,d)
                r.update(kappa=kappa,projected_positive_alignment2=eta2,raw_explained=raw_explained,
                         repaired_explained=1-repaired_error,raw_error=raw_error,repaired_error=repaired_error,
                         repair_gain=raw_error-repaired_error,alpha=alpha,beta=beta,
                         zero_scale=alpha==0,eligible_states=before['n'],
                         accuracy_raw=before['accuracy'],accuracy_repaired=after['accuracy'],
                         regret_raw=before['regret'],regret_repaired=after['regret'])
                rows.append(r)
    summary=[]
    metrics=('kappa','raw_explained','repaired_explained','repair_gain','raw_error','repaired_error','accuracy_raw','accuracy_repaired')
    for archive,model,cohort in ARCHIVES:
        for channel in ('A_j','A_reference'):
            cc=[r for r in coverage if r['archive']==archive and r['split']=='transfer']
            ss=[r for r in rows if r['archive']==archive and r['split']=='transfer' and r['channel']==channel and r['varying']]
            s={'archive':archive,'model':model,'cohort':cohort,'channel':channel,'total_pages':len(cc),
               'complete_pages':sum(r['complete'] for r in cc),'varying_pages':len(ss),'zero_scale':sum(r['zero_scale'] for r in ss)}
            for m in metrics:
                values=[r[m] for r in ss if r.get(m) is not None]
                s['mean_'+m]=float(np.mean(values)) if values else None
                if m in ('raw_explained','repaired_explained','repair_gain'):
                    s['ci_'+m]=interval(values)
            s['accuracy_gain_ci']=interval([r['accuracy_repaired']-r['accuracy_raw'] for r in ss if r['accuracy_raw'] is not None])
            summary.append(s)
    assert max(checks.values())<1e-8,checks
    for path,digest in hashes.items():assert base.sha(ROOT/path)==digest
    output={'passed':True,'role':'Retrospective existing-data full-cube oracle nearest-gradient repair plus recalibration. Not a held-out algorithm.',
            'definitions':{'eta2':'positive alignment squared between centered projected credit and centered support gradient',
                           'raw_explained':'(1-kappa)*eta2','repaired_explained':'eta2','repair_gain':'kappa*eta2'},
            'threshold':THRESH,'incomplete_policy':'retained in coverage; no imputation of absent credit',
            'confidence_intervals':'pointwise paired page bootstrap, 20000 resamples, fixed seed; readers/spans share pages',
            'source_sha256':hashes,'script_sha256':base.sha(Path(__file__)), 'checks':checks,
            'coverage':coverage,'rows':rows,'summary':summary}
    OUT.with_suffix('.json').write_text(json.dumps(output,indent=2,allow_nan=False),encoding='utf-8')
    with OUT.with_suffix('.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
    print(json.dumps({'checks':checks,'summary':summary},indent=2))

if __name__=='__main__':main()
