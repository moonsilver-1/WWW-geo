"""Offline evaluation. The prespecified primary endpoint is guard_pair minus guard_add."""
from pathlib import Path
import csv,json,hashlib,time,sys
import numpy as np
from score_qa import score_answer,paired_bootstrap,TAGS
from odd_select import select,ids
root=Path('results/odd32_v1')
P={p['page']:p for p in map(json.loads,open('offline/pages.jsonl'))}
assert len(P)==1000
sha=lambda p:hashlib.sha256(p.encode()).hexdigest()
test=set(sorted([p for p in P if P[p]['cohort']=='new964'],key=sha)[700:])
assert len(test)==264
def write(name,rows):
    if not rows:return
    path=root/(name+'.csv')
    tmp=path.with_suffix('.part')
    with tmp.open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    tmp.replace(path)
def report():
    rows=[];page_rows=[];counts={}
    for model in ['qwen3vl8b','smolvlm2_22b']:
        runs={}
        for f in sorted((root/model).glob('*.json')):
            r=json.loads(f.read_text());p=P[r['page']]
            assert sha(r['page'])==f.stem and r['model']==model and r['states']==ids.tolist()
            assert r['signature']==(root/'protocol.sha').read_text().strip()
            assert len(r['masks'])==9 and len(r['answers'])==10
            assert select(p,r['reference'],r['nref'],r['draft'])[0]==r['masks']
            cache={};metrics={}
            for m,v in r['answers'].items():
                if m!='full':
                    z=tuple(r['masks'][m]);assert len(set(z))==len(z)==2 and cache.setdefault(z,v)==v
                a=score_answer(v,p['aliases'],p['statement'])
                metrics[m]=[a['alias_hit'],a['em'],int(a['abstain']),int(not TAGS.sub(' ',v).strip())]
            assert len(cache)==r['decodes']
            runs[r['page']]=metrics
            page_rows.append(dict(model=model,page=r['page'],cohort=p['cohort'],**{k:v[0] for k,v in metrics.items()}))
        counts[model]=len(runs)
        if not runs:continue
        for group,keys in [('all',list(runs)),('new964',[p for p in runs if P[p]['cohort']=='new964']),('test264',[p for p in runs if p in test])]:
            if not keys:continue
            for rule in ['guard','field','plain']:
                m=rule+'_pair'
                for control in [rule+'_add',rule+'_cite','full']:
                    x,y=[np.array([runs[k][method] for k in keys],int) for method in [m,control]]
                    z=x[:,0]-y[:,0];lo,hi=paired_bootstrap(z)
                    rows.append(dict(model=model,group=group,method=m,control=control,n=len(keys),hits=x[:,0].sum(),base=y[:,0].sum(),wins=sum(z>0),losses=sum(z<0),gain_pp=100*z.mean(),lo=100*lo if lo!=None else '',hi=100*hi if hi!=None else '',em=x[:,1].sum(),control_em=y[:,1].sum(),abstain=x[:,2].sum(),control_abstain=y[:,2].sum(),invalid=x[:,3].sum(),control_invalid=y[:,3].sum()))
    write('summary',rows);write('by_page',page_rows)
    print(time.ctime(),counts,flush=True)
    return min(counts.values())==1000
for _ in range(576):
    if report() or 'wait' not in sys.argv:break
    time.sleep(300)
