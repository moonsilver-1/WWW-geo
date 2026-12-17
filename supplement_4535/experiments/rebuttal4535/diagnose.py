import json,hashlib,re,sys,csv
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import selectors_qa as sel
from score_qa import score_answer,contains_alias,norm
def rows(f):return list(map(json.loads,Path(f).read_text(encoding='utf8').splitlines()))
def anchors(p):
    return {i for i,b in enumerate(p['blocks']) if b['type']=='T' and all(any(contains_alias(norm(b['text']),x) for x in g) for g in p['aliases'])}
def run(pages,runs,out):
    out.mkdir(exist_ok=True,parents=True)
    pages={p['page']:p for p in rows(pages)}
    summary=defaultdict(Counter);cases=[];seen=0;dup=0
    for r in rows(runs):
        p=pages[r['page']]
        assert p['cohort']==r['cohort'] and sel.train_states()==r['states']
        seed=int.from_bytes(hashlib.sha256(p['page'].encode()).digest()[:8],'big')
        choices=sel.select_evidence(r['whole'],r['n_response_tokens'],tie_seed=seed)
        assert [b['tag'] for b in p['blocks']]==list(range(1,7))
        cache={};a=anchors(p)
        for m,v in choices.items():
            x,y=v['top2'];assert x!=y and v['top1']==[x] and v['top2']==r['selection'][m]['top2'] and v['top1']==r['selection'][m]['top1']
            ans=[r['answers'][m+'_'+str(n)] for n in (1,2)]
            for k,mask in enumerate([(x,),tuple(sorted([x,y]))]):
                if mask in cache:dup+=1
                assert cache.setdefault(mask,ans[k])==ans[k]
            if p['cohort']!='new964':continue
            b=p['blocks']
            first,second=[score_answer(t,p['aliases'],p['statement']) for t in ans]
            h1,h2=first['alias_hit'],second['alias_hit']
            c=summary[r['model'],m]
            add_image=b[y]['type']=='I'
            c.update(dict(n=1,hit1=h1,hit2=h2,anchor1=x in a,anchor2=bool(a&{x,y}),only_anchor1=(x in a)*h1,only_anchor2=bool(a&{x,y})*h2,loss=h1>h2,win=h2>h1,loss_refusal=(h1>h2)*second['abstain'],loss_image=(h1>h2)*add_image,loss_anchor=(h1>h2)*(x in a),loss_before=(h1>h2)*(y<x),loss_exact=(h1>h2)*(ans[1].strip()=='INSUFFICIENT EVIDENCE'),loss_aliashit=(h1>h2)*second['alias_present'],win_image=(h1<h2)*add_image,added_image=add_image,at_risk_image=h1*add_image,at_risk_before=h1*(y<x)))
            if h1!=h2:
                cases.append(dict(model=r['model'],page=p['page'],group=p['group'],method=m,first=x+1,added=y+1,added_image=add_image,first_anchor=x in a,extra_anchor=y in a,hit1=h1,hit2=h2,refused=second['abstain'],question=p['question'],gold=p['aliases'][0][0],ev1=b[x].get('text','[image]'),ev2=b[y].get('text','[image]'),answer1=ans[0],answer2=ans[1]))
        assert len(cache)+1==r['decodes'];seen+=1
    print('checked',seen,'shared mask comparisons',dup)
    for name,items in [('changes',cases),('summary',[dict(model=k[0],method=k[1],**v) for k,v in summary.items()])]:
        with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
    for k,c in summary.items():
        if k[1] in ['contextcite','pairwise']:print(k,dict(c))
    for case in [x for x in cases if x['method']=='pairwise' and x['hit1'] and x['model'].startswith('qwen')][:4]:print(case)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],Path(sys.argv[3]))
