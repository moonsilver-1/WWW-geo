"""Paired post-hoc diagnostics. Never use reference, anchors or hit labels in selection."""
import csv,sys,hashlib,json
from pathlib import Path
import numpy as np
from collections import defaultdict
from diagnose import rows,anchors
from score_qa import score_answer,TAGS
from qa_candidates import picks
from selectors_qa import _ridge,train_states,_BITS,_DESIGN,select_evidence
from extra_report import interval
def export(path,data):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def report(base):
    ps={r['page']:r for r in rows(base.parent.parent/'pages.jsonl')}
    qs=rows(base/'qa.jsonl')
    cubes={(r['model'],r['page']):r for r in rows(base/'cubes.jsonl')}
    vals=defaultdict(list); perpage=[]
    for r in qs:
        if r['cohort']!='new964':continue
        k=r['model'];page=r['page'];p=ps[page];a=anchors(p)
        def rec(n,v):vals[k,n].append(float(v))
        masks=picks(r)
        full=r['answers']['full']
        rec('full_hit',score_answer(full,p['aliases'],p['statement'])['alias_hit'])
        rec('leftover_tag',bool(TAGS.search(r['draft'])))
        rec('no_anchor',not a)
        y={}
        for m,mask in masks.items():
            cov=bool(set(mask)&a)
            rec(m+'_anchor',cov)
            if m not in r['answers']:continue
            ans=r['answers'][m]
            info=score_answer(ans,p['aliases'],p['statement'])
            h=info['alias_hit'];y[m]=h
            rec(m+'_hit',h);rec(m+'_abstain',info['abstain'])
            rec(m+'_alias_no_refusal_filter',info['alias_present'])
            rec(m+'_hit_and_anchor',cov*h)
            rec(m+'_hit_no_anchor',(1-cov)*h)
            if cov:rec(m+'_given_anchor',h)
            perpage.append(dict(page=page,group=p['group'],model=k,method=m,hit=h,anchor=int(cov),abstain=info['abstain'],image=int(any(p['blocks'][i]['type']=='I' for i in mask))))
        for m in ['contextcite','pairwise','additive']:
            rec(m+'_2minus1',y[m+'_2']-y[m+'_1'])
            rec(m+'_2minus1_when_anchor1',(y[m+'_2']-y[m+'_1'])) if set(masks[m+'_1'])&a else None
        for n in ('1','2'):
            rec('gap_'+n,y['pairwise_'+n]-y['contextcite_'+n])
            rec('coverage_gap_'+n,bool(set(masks['pairwise_'+n])&a)-bool(set(masks['contextcite_'+n])&a))
        if (k,page) not in cubes:continue
        cube=cubes[k,page]
        support=np.array(cube['whole'])
        for n in (1,2):
            for m in ('pairwise','retain','contextcite'):
                mask=masks[m+'_'+str(n)]
                retained=sum(32>>i for i in mask)
                rec(m+str(n)+'_retained_gold_support',support[retained])
                rec(m+str(n)+'_removed_gold_drop',support[63]-support[63-retained])
        # Same 32 queries and seed on the independent gold-statement cube, for diagnosis only.
        seed=int.from_bytes(hashlib.sha256(page.encode()).digest()[:8],'big')
        choices=select_evidence(support,cube['n_response_tokens'],tie_seed=seed)
        for m in ('pairwise','contextcite'):
            rec(m+'_gold_anchor1',choices[m]['top1'][0] in a)
    table=[]
    for (k,metric),v in sorted(vals.items()):
        n,mean,lo,hi=interval(v)
        table.append(dict(model=k,metric=metric,n=n,mean=mean,lo=lo,hi=hi))
        if metric in ['pairwise_2minus1','contextcite_2minus1','gap_1','gap_2','coverage_gap_1','coverage_gap_2','leftover_tag','no_anchor'] or metric.endswith(('_anchor','_given_anchor','_gold_anchor1')):
            print(k,metric,n,*(round(z*100,1) for z in [mean,lo,hi]))
    export(base/'metrics.csv',table);export(base/'events.csv',perpage)
if __name__=='__main__':report(Path(sys.argv[1]))
