"""Exploratory replay of archived direct-answer pairs. Never reads human evidence votes."""
from pathlib import Path
import os
for var in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[var]='1'
import csv,json,hashlib,tarfile
from itertools import combinations
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import GroupKFold
from score_qa import score_answer,paired_bootstrap
from definition_form import structure
from draft_anchor import norm
import selectors_qa as s
base=Path(__file__).resolve().parents[2]/'results/rebuttal4535'
out=base/'qa_audit/crossfit_pairs'
def archive(file,prefix):
    rows={}
    with tarfile.open(base/'qa_audit'/file) as t:
        for f in t:
            if not f.isfile() or not f.name.startswith(prefix+'/'):continue
            v=json.load(t.extractfile(f))
            assert v['page'] not in rows and Path(f.name).stem==hashlib.sha256(v['page'].encode()).hexdigest()
            rows[v['page']]=v
    return rows

def features(question,blocks,draft,ids,y,n):
    assert list(ids)==s.train_states() and len(y)==32
    pair=s._ridge(y,ids,2)[1]
    add=s._ridge(y,ids,1)[1]
    proj=pair.mean()+s._X@(s._X.T@pair/64)
    cite=s._BITS@s._contextcite(y,np.array(ids),n)[0]
    form,link,risk=structure(question,blocks)
    zs=[z for z in combinations(range(6),2) if not any(form) or any(form[j] for j in z)]
    texts=[norm(b.get('text','')) for b in blocks]
    dt=set(norm(draft).split())
    x=[]
    for a,b in zs:
        a,b=sorted((a,b),key=lambda j:(form[j],link[j]),reverse=True)
        u=[]
        for j in [a,b]:
            tok=texts[j].split()
            u.extend([form[j],link[j],risk[j],int(blocks[j]['type']=='I'),len(tok),
                      int(norm(draft) in texts[j]),len(dt.intersection(tok))/max(1,len(dt)),
                      int(':' in blocks[j].get('text','')),int('(' in blocks[j].get('text',''))])
        u.extend([len(set(texts[a].split())&set(texts[b].split())),len(dt)])
        x.append(u)
    result={'text':np.array(x)}
    for name,pred in [('pair',pair),('add',add),('projected',proj),('cite',cite)]:
        p=(pred-pred.mean())/max(pred.std(),1.e-8)
        vals=[]
        for a,b in zs:
            a,b=sorted((a,b),key=lambda j:(form[j],link[j]),reverse=True)
            i,j=32>>a,32>>b
            bg=np.array([z for z in range(64) if not z&(i+j)])
            margin=p[bg+i+j]-p[bg+i]-p[bg+j]+p[bg]
            gain=p[bg+i+j]-p[bg+i]
            vals.append([p[i+j],p[i],p[j],p[i+j]-p[i],p[i+j]-p[j],gain.mean(),gain.std(),
                         np.min(gain),np.max(gain),margin.mean(),abs(margin.mean()),p[63]-p[63-i-j]])
        result[name]=np.column_stack((x,np.round(vals,8)))
    return zs,result

def run():
    raw=archive('smol32fresh.tgz','fresh')
    grid=archive('smol_grid_audit.tgz','pair_grid')
    pages={p['page']:p for p in map(json.loads,(base/'pages.jsonl').read_text('utf8').splitlines())}
    assert set(raw)==set(grid)==set(pages) and len(pages)==1000
    dataset=[]
    for key in sorted(pages):
        p,r,g=pages[key],raw[key],grid[key]
        assert r['revision']==g['revision'] and r['prompt_hash']==g['prompt']
        zs,x=features(p['question'],p['blocks'],r['draft'],tuple(r['states']),np.array(r['reference']),r['n_reference_tokens'])
        assert list(map(list,zs))==g['masks'] and len(g['answers'])==len(zs)
        y=[score_answer(v,p['aliases'],p['statement']) for v in g['answers']]
        dataset.append((key,norm(p['question']),zs,x,np.array([v['alias_hit'] for v in y]),np.array([v['em'] for v in y])))
    rows=[]
    groups=np.array([r[1] for r in dataset])
    for fold,(tr,te) in enumerate(GroupKFold(n_splits=5).split(groups,groups=groups)):
        assert not set(groups[tr])&set(groups[te])
        y=np.concatenate([dataset[i][4] for i in tr])
        w=np.concatenate([np.full(len(dataset[i][4]),1/len(dataset[i][4])) for i in tr])
        rr=[dict(page=dataset[i][0],fold=fold) for i in te]
        for method in dataset[0][3]:
            xtrain=np.vstack([dataset[i][3][method] for i in tr])
            model=ExtraTreesClassifier(n_estimators=160,min_samples_leaf=5,max_features=1.,random_state=4535+fold,n_jobs=3)
            model.fit(xtrain,y,sample_weight=w)
            pp=model.predict_proba(np.vstack([dataset[i][3][method] for i in te]))[:,1]
            offset=0
            for item,i in zip(rr,te):
                _,_,zs,_,hit,em=dataset[i]
                j=pp[offset:offset+len(zs)].argmax()
                offset+=len(zs)
                item.update({method:hit[j],method+'_em':em[j],method+'_mask':str(zs[j])})
            assert offset==len(pp)
        rows.extend(rr)
    assert len(set(r['page'] for r in rows))==1000
    stats=[]
    for method in ['cite','add','projected','text']:
        for suffix in ['','_em']:
            x,y=[np.array([r[k+suffix] for r in rows]) for k in ['pair',method]]
            z=x-y;lo,hi=paired_bootstrap(z)
            stats.append(dict(metric=suffix or 'alias_hit',control=method,hits=x.sum(),baseline=y.sum(),wins=(z>0).sum(),losses=(z<0).sum(),pp=z.mean()*100,lo=lo*100,hi=hi*100))
            print(stats[-1])
    out.mkdir(exist_ok=True)
    for name,data in [('pages',rows),('summary',stats)]:
        with (out/(name+'.csv')).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=data[0]);writer.writeheader();writer.writerows(data)
if __name__=='__main__':run()
