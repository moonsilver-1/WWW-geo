"""At most two blocks. Use the already fitted draft response, no extra calls."""
from definition_run import *
from draft_anchor import norm
import selectors_qa as s
import csv,numpy as np
from score_qa import paired_bootstrap,score_answer
def decide(p,form,masks,states,y,n_tokens,draft):
    ids=tuple(states)
    _,pair,_=s._ridge(y,ids,2)
    coef,_,_=s._contextcite(y,np.array(ids),n_tokens)
    linear=s._BITS@coef
    choices={}
    for name,values in [('form_pair',pair),('form_linear',linear)]:
        first,second=masks[name+'_1'],masks[name+'_2']
        i=first[0]
        single=32>>i
        both=sum(32>>j for j in second)
        # Trust draft support only when its wording has textual support in the core.
        # If it lacks support, avoid adding context that reinforces the ungrounded draft.
        grounded=norm(draft) in norm(p['blocks'][i].get('text',''))
        gain=values[both]-values[single]
        stop=bool(form[i] and i in second and not grounded and gain>1e-10)
        choices[name]=name+('_1' if stop else '_2')
    return choices
def report(group,ids):
    frozen=dest/'gate_freeze.json'
    config=dict(hash=digest(Path(__file__).read_text()),test=split['test'],primary='form_pair vs form_linear, at most two, alias hit')
    if not frozen.exists():
        assert group=='development'
        frozen.write_text(json.dumps(config))
    assert json.loads(frozen.read_text())==config
    selections=[]
    for h in ids:
        f=dest/'ready'/(h+'.json')
        if not f.exists():return False
        row=json.loads(f.read_text());raw=(root/'fresh'/f.name).read_text()
        assert row['source']==digest(raw)
        r=json.loads(raw)
        picks=decide(pages[h],row['form'],row['masks'],r['states'],np.asarray(r['reference']),r['n_reference_tokens'],r['draft'])
        sels={m:row['answers'][label] for m,label in picks.items()}
        selections.append((h,picks,{**sels,**row['answers'],'contextciteRef_2':r['answers']['contextciteRef_2']}))
    P={digest(p['page']):p for p in map(json.loads,open('offline/pages.jsonl'))}
    scores=[{m:score_answer(a,P[h]['aliases'],P[h]['statement']) for m,a in ans.items()} for h,_,ans in selections]
    data=[]
    for b in ['form_linear','form_pair_2','form_linear_2','contextciteRef_2']:
        a='form_pair'
        x,y=np.array([[s[a]['alias_hit'],s[b]['alias_hit']] for s in scores],int).T
        z=x-y
        lo,hi=paired_bootstrap(z)
        data.append(dict(method=a,control=b,n=len(ids),hits=x.sum(),control_hits=y.sum(),wins=sum(z>0),losses=sum(z<0),gain_pp=round(100*z.mean(),3),lo=round(100*lo,3),hi=round(100*hi,3),em=sum(s[a]['em'] for s in scores),control_em=sum(s[b]['em'] for s in scores),stops=sum(m[a].endswith('_1') for _,m,_ in selections),control_stops=sum(m.get(b,b).endswith('_1') for _,m,_ in selections)))
    path=dest/('gate_'+group+'.csv')
    with path.with_suffix('.tmp').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
    path.with_suffix('.tmp').replace(path)
    print(group,data[0],flush=True);return True
if __name__=='__main__':
    check()
    for group,ids in [('development',dev),('test',split['test']),('all',sorted(pages))]:
        for num in range(1440):
            if (dest/('gate_'+group+'.csv')).exists() or report(group,ids):break
            time.sleep(60)
