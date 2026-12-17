"""Post-hoc paired evaluation. No answers or labels enter routing."""
import csv,numpy as np
from definition_run import *
from draft_anchor import norm
from score_qa import score_answer,paired_bootstrap

def conflict(p,fields,draft):
    d=norm(draft)
    if not d.strip() or not any(fields):return False
    matches=[i for i,b in enumerate(p['blocks']) if d in norm(b.get('text',''))]
    return bool(matches) and not any(fields[i] for i in matches)

def run():
    check()
    records=[]
    for h,p in pages.items():
        f=dest/'ready'/(h+'.json')
        if not f.exists():f=dest/'pending'/f.name
        row=json.loads(f.read_text())
        text=(root/'fresh'/f.name).read_text()
        assert row['source']==digest(text)
        raw=json.loads(text)
        stop=conflict(p,row['form'],raw['draft'])
        masks={}
        for policy,base in [('pair','retainRef'),('linear','contextciteRef')]:
            for k in ('1','2'):
                masks[policy+k]=row['masks']['form_'+policy+'_'+k] if stop else raw['policies'][base+'_2']
        masks.update({m:raw['policies'][m] for m in ['contextciteRef_2','retainRef_2','full']})
        cache={}
        for o in [raw,row]:
            for m,v in o['answers'].items():
                z=tuple(o.get('policies',o.get('masks'))[m])
                assert cache.setdefault(z,v)==v
        records.append((h,stop,{m:cache.get(tuple(z)) for m,z in masks.items()}))
    labels={digest(p['page']):p for p in map(json.loads,open('offline/pages.jsonl'))}
    rows=[]
    for h,stop,ans in records:
        p=labels[h]
        rows.append((h,stop,{m:score_answer(v,p['aliases'],p['statement']) if v is not None else None for m,v in ans.items()}))
    results=[]
    for group,ids in [('dev',set(dev)),('all',set(pages)),('test',set(split['test']))]:
        subset=[(s,d) for h,s,d in rows if h in ids]
        for k in '21':
            for b in ['contextciteRef_2','linear'+k,'retainRef_2','full']:
                m='pair'+k
                valid=[d for s,d in subset if d[m]!=None and d[b]!=None]
                x,y=np.array([(d[m]['alias_hit'],d[b]['alias_hit']) for d in valid],int).T
                z=x-y;lo,hi=paired_bootstrap(z)
                miss=len(ids)-len(valid)
                results.append(dict(group=group,policy='exact2' if k=='2' else 'upto2',control=b,n=len(ids),switched=sum(s for s,d in subset),missing=miss,hits=x.sum(),control_hits=y.sum(),wins=sum(z>0),losses=sum(z<0),gain_pp=round(100*z.mean(),3) if not miss else '',lo=round(100*lo,3) if not miss else '',hi=round(100*hi,3) if not miss else '',worst=100*(z.sum()-miss)/len(ids),best=100*(z.sum()+miss)/len(ids),em=sum(d[m]['em'] for d in valid),control_em=sum(d[b]['em'] for d in valid)))
    path=dest/'conflict.csv'
    with path.with_suffix('.tmp').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=results[0]);w.writeheader();w.writerows(results)
    path.with_suffix('.tmp').replace(path)
    return all(not r['missing'] for r in results)
if __name__=='__main__':
    for step in range(1440):
        if run() or 'wait' not in sys.argv:break
        time.sleep(60)
