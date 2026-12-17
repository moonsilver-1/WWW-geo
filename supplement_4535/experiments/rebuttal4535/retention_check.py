"""Matched exploratory top-two policies for a fixed Smol answerer."""
from crossfit_pairs import archive,base,csv,json,s,np,structure,score_answer,paired_bootstrap,combinations
from odd_select import X,ids
from collections import defaultdict
import sys
logit='--logit' in sys.argv
out=base/('qa_audit/retention_logit' if logit else 'qa_audit/retention_check')
def choose(question,blocks,r,transfer):
    original=np.array(r['reference'])
    n=r['nref'] if transfer else r['n_reference_tokens']
    lp=np.minimum(original*n,-np.finfo(float).eps)
    y=lp-np.log(-np.expm1(lp)) if logit else original
    states=tuple(r['states'])
    if transfer:
        assert tuple(ids)==states
        b=X[ids].T@y/32
        pair=X@b
        add=X[:,:7]@b[:7]
    else:
        assert list(states)==s.train_states()
        pair=s._ridge(y,states,2)[1]
        add=s._ridge(y,states,1)[1]
    cite=s._BITS@s._contextcite(original,np.array(states),n)[0]
    form,link,risk=structure(question,blocks)
    zs=[z for z in combinations(range(6),2) if not any(form) or any(form[j] for j in z)]
    bonus=np.array([sum(2*link[j]-3*risk[j] for j in z if not form[j]) for z in zs]) if any(form) else 0
    picks=defaultdict(dict)
    for name,v in [('pair',pair),('cite',cite),('add',add)]:
        p=(v-v.mean())/max(v[list(states)].std(),1.e-8)
        ij=np.array([[32>>a,32>>b] for a,b in zs])
        first=np.array([max(z,key=lambda j:(form[j],p[32>>j])) for z in zs])
        i=32>>first
        both=ij.sum(axis=1)
        j=both-i
        impact=p[both]-p[j]
        delta=p[both]-p[i]
        for label,val in [('retain',p[both]),('stable',p[i]-abs(delta)),
                          ('conditional',impact-abs(delta)),('joint',np.minimum(impact,delta))]:
            for suffix,extra in [('',0),('_linked',bonus)]:
                picks[label+suffix][name]=int(np.argmax(np.round(val+extra,9)))
    return zs,picks

def run():
    pages={p['page']:p for p in map(json.loads,(base/'pages.jsonl').read_text('utf8').splitlines())}
    grid=archive('smol_grid_audit.tgz','pair_grid')
    out.mkdir(exist_ok=True)
    with (out/'choices.jsonl').open('w') as f,(out/'summary.csv').open('w',newline='') as h:
        w=csv.writer(h)
        w.writerow('selector policy metric pair cite add wins losses pp lo hi'.split())
        for src,file,prefix in [('smol','smol32fresh.tgz','fresh'),('qwen','odd32_v1/odd_qwen_audit.tgz','results/odd32_v1/qwen3vl8b')]:
            raw=archive(file,prefix)
            assert set(raw)==set(grid)==set(pages) and len(grid)==1000
            scores=defaultdict(list)
            for k in sorted(raw):
                r,p,g=raw[k],pages[k],grid[k]
                if src=='smol':assert r['revision']==g['revision'] and r['prompt_hash']==g['prompt']
                zs,picks=choose(p['question'],p['blocks'],r,src=='qwen')
                assert list(map(list,zs))==g['masks']
                f.write(json.dumps(dict(page=k,selector=src,indices=picks))+'\n')
                ys=[score_answer(v,p['aliases'],p['statement']) for v in g['answers']]
                for policy,d in picks.items():
                    for metric in ['alias_hit','em']:
                        scores[policy,metric].append([int(ys[d[m]][metric]) for m in ['pair','cite','add']])
            for (policy,metric),rows in scores.items():
                a=np.array(rows)
                diff=a[:,0]-a[:,1]
                ci=np.round(np.array(paired_bootstrap(diff))*100,3)
                row=[src,policy,metric,*a.sum(0),sum(diff>0),sum(diff<0),diff.sum()/10,*ci]
                w.writerow(row)
                if metric=='alias_hit':print(*row)
if __name__=='__main__':run()
