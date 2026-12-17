import csv,json,time,sys
from pathlib import Path
import numpy as np
from collections import defaultdict
from score_qa import score_answer
from extra_report import interval
def loadname(path):return json.loads(path.read_text())
def report(out):
    out.mkdir(exist_ok=True,parents=True)
    pages={x['page']:x for x in map(json.loads,Path('offline/pages.jsonl').read_text().splitlines())}
    acc=defaultdict(list);changed=[]
    for task in ['probe','holdout']:
        for path in (Path('results')/task).glob('*/*.json'):
            obj=loadname(path);k=obj['model'];p=pages[obj['page']]
            orig=loadname(Path('results/qa')/k/path.name) if task=='probe' else None
            hit={}
            def rec(name,val):acc[task,k,name].append(float(val))
            for label,answer in obj['answers'].items():
                d=score_answer(answer,p['aliases'],p['statement'])
                hit[label]=d['alias_hit'];rec(label,hit[label]);rec('refusal_'+label,d['abstain'])
                if task=='probe' and label.endswith('_raw') and label[:-4] in orig['answers']:
                    rec('replay_'+label,answer==orig['answers'][label[:-4]])
            if task=='probe':
                for m in ['pairwise','contextcite']:
                    for j in ('1','2'):
                        name=m+'_'+j+'_'
                        for style in (['breaks','extract','neutral','reverse'] if j=='2' else ['breaks','extract','neutral']):
                            rec(name+style+'_minus_raw',hit[name+style]-hit[name+'raw'])
                    rec(m+'_raw_2minus1',hit[m+'_2_raw']-hit[m+'_1_raw'])
                    rec(m+'_breaks_2minus1',hit[m+'_2_breaks']-hit[m+'_1_breaks'])
                    if hit[m+'_1_raw'] and not hit[m+'_2_raw']:
                        for style in ('breaks','extract','neutral','reverse'):
                            rec('rescued_'+m+'_'+style,hit[m+'_2_'+style])
                for j in ('1','2'):
                    for m in ('pairwise','contextcite','retain'):
                        rec('retainRef_minus_'+m+'_'+j,hit['retainRef_'+j+'_raw']-hit[m+'_'+j+'_raw'])
            else:
                for j in ('1','2'):
                    for m in ['pairwise','retain','contextciteRef','pairwiseRef','additiveRef','kernelshapRef']:
                        rec('retainRef_minus_'+m+'_'+j,hit['retainRef_'+j]-hit[m+'_'+j])
            changed.append(dict(model=k,task=task,page=obj['page'],**hit))
    for name,records in [('overview',[dict(task=t,model=k,metric=m,**dict(zip(['pages','mean','lo','hi'],interval(v)))) for (t,k,m),v in sorted(acc.items())]),('pages',changed)]:
        if not records:continue
        temp=out/(name+'.tmp')
        with temp.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(x for r in records for x in r)))
            w.writeheader();w.writerows(records)
        temp.replace(out/(name+'.csv'))
    print(time.ctime(),len(changed))
    return len(changed)
if __name__=='__main__':
    for _ in range(240 if 'wait' in sys.argv else 1):
        if report(Path('results')/sys.argv[1])>=400 or 'wait' not in sys.argv:break
        time.sleep(120)
