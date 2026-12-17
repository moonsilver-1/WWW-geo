"""Offline paired comparisons. The oracle is a diagnostic ceiling only."""
from definition_run import *
import numpy as np,csv
from score_qa import score_answer,paired_bootstrap
from pair_stability import predict
grid=root/'pair_grid'
d=root/'pair_stability'
d.mkdir(exist_ok=True)
check()
def evaluate(group,ids,primary=None):
    labels={digest(p['page']):p for p in map(json.loads,open('offline/pages.jsonl'))}
    rows=[];extra=0;count=0
    for h in ids:
        p=pages[h]
        raw=json.loads((root/'fresh'/(h+'.json')).read_text())
        a=json.loads((dest/'ready'/(h+'.json')).read_text())
        picks=predict(p,raw['states'],raw['reference'],raw['n_reference_tokens'],raw['draft'])
        picks.update({m:tuple(a['masks'][m]) for m in ['form_pair_2','form_linear_2']})
        g=json.loads((grid/(h+'.json')).read_text())
        assert g['prompt']==raw['prompt_hash']==a['prompt'] and g['page']==p['page']
        extra+=g['extra'];count+=len(g['masks'])
        answers={tuple(k):v for k,v in zip(g['masks'],g['answers'])}
        assert all(answers[picks[m]]==a['answers'][m] for m in ['form_pair_2','form_linear_2'])
        scores={k:score_answer(v,labels[h]['aliases'],labels[h]['statement']) for k,v in answers.items()}
        rec={m:scores[k] for m,k in picks.items()}
        rec['oracle']=max(scores.values(),key=lambda x:x['alias_hit'])
        rows.append(rec)
    methods=['oracle','form_pair_2']+([primary] if primary else [m for m in picks if not m.startswith('form')])
    out=[]
    for m in methods:
        controls=['form_linear_2']
        if primary and m==primary:controls+=['form_pair_2']+[m.split('_')[0]+'_'+x for x in ['add','projected','cite']]
        for b in controls:
            x,y=np.array([(r[m]['alias_hit'],r[b]['alias_hit']) for r in rows],int).T
            z=x-y;lo,hi=paired_bootstrap(z) if primary else (0,0)
            out.append(dict(method=m,baseline=b,n=len(ids),hit=x.sum(),base_hit=y.sum(),win=sum(z>0),loss=sum(z<0),gain_pp=round(100*z.mean(),3),lo=round(100*lo,3) if primary else '',hi=round(100*hi,3) if primary else '',em=sum(r[m]['em'] for r in rows),base_em=sum(r[b]['em'] for r in rows),pairs=count,new_decodes=extra))
    with (d/(group+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
    print(group,len(ids),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='dev':
        covered=[h for h in dev if (grid/(h+'.json')).exists()]
        evaluate('development' if len(covered)==602 else 'progress',covered)
    else:
        name=sys.argv[1]
        cfg=dict(primary=name,code=digest(Path('src/pair_stability.py').read_text()),split=split['test'])
        f=d/'plan.json'
        if not f.exists():save(f,cfg)
        assert json.loads(f.read_text())==cfg
        for i in range(1000):
            if all((grid/(h+'.json')).exists() for h in pages):break
            time.sleep(10)
        for group,ids in [('development_final',dev),('remaining',[h for h in pages if h not in dev]),('test264',split['test']),('all',list(pages))]:evaluate(group,ids,name)
