"""Exploratory supervised reranking. Five deterministic folds by page.
Same training outcomes, feature map and learner for all surrogate orders.
"""
from pair_eval import *
from definition_form import structure
from draft_anchor import norm
from itertools import combinations
import selectors_qa as s
def features(p,r):
    ids=tuple(r['states']);assert list(ids)==s.train_states()
    y=np.asarray(r['reference'])
    _,pa,_=s._ridge(y,ids,2)
    _,ad,_=s._ridge(y,ids,1)
    c,_,_=s._contextcite(y,np.asarray(ids),r['n_reference_tokens'])
    pr=pa.mean()+s._X@(s._X.T@pa/64)
    texts=[norm(b.get('text','')) for b in p['blocks']]
    draft=norm(r['draft']);dt=set(draft.split())
    form,link,risk=structure(p['question'],p['blocks'])
    zs=[z for z in combinations(range(6),2) if not any(form) or any(form[t] for t in z)]
    features={}
    for name,pred in [('pair',pa),('linear',ad),('projected',pr),('cite',s._BITS@c)]:
        x=[]
        scale=max(np.std(pred),1.e-8)
        for z in zs:
            a,b=sorted(z,key=lambda j:(form[j],link[j]),reverse=True)
            i,j=32>>a,32>>b
            ta,tb=texts[a],texts[b]
            core=float(draft in ta);aux=float(draft in tb)
            common=len(dt.intersection(tb.split()))/max(1,len(dt))
            vis=float(p['blocks'][b]['type']=='I')
            score=(pred[i+j]-pred.mean())/scale
            marginal=(pred[i+j]-pred[i])/scale
            solo=(pred[j]-pred[0])/scale
            joint=marginal-solo
            bits=np.arange(64)[np.arange(64)&j==0]
            spread=np.std(pred[bits+j]-pred[bits])/scale
            base=[form[a],form[b],link[a],link[b],risk[a],risk[b],vis,core,aux,common,
                  np.log1p(len(tb.split())),np.log1p(len(ta.split())),len(set(ta.split()) & set(tb.split()))/max(1,len(set(ta.split())))]
            # Linear models yield zero curvature and zero conditional spread.
            v=np.round([score,marginal,solo,joint,abs(joint),spread,max(0,marginal),abs(marginal)],9)
            x.append(np.r_[base,v,core*v,aux*v,vis*v])
        features[name]=np.asarray(x)
    return zs,features
def main():
    labels={digest(p['page']):p for p in map(json.loads,open('offline/pages.jsonl'))}
    dataset=[]
    for h,p in sorted(pages.items()):
        raw=json.loads((root/'fresh'/(h+'.json')).read_text())
        zs,x=features(p,raw)
        g=json.loads((grid/(h+'.json')).read_text())
        assert list(map(list,zs))==g['masks']
        scores=[score_answer(v,labels[h]['aliases'],labels[h]['statement']) for v in g['answers']]
        dataset.append((h,x,np.array([v['alias_hit'] for v in scores]),np.array([v['em'] for v in scores])))
    rows=[]
    for fold in range(5):
        train=[item for j,item in enumerate(dataset) if j%5!=fold]
        test=[item for j,item in enumerate(dataset) if j%5==fold]
        assert not ({r[0] for r in train}&{r[0] for r in test})
        w={}
        for name in dataset[0][1]:
            A=[];Y=[]
            for _,x,y,_ in train:
                if not np.ptp(y):continue
                # One equally weighted observation per page with any ranking signal.
                A.append(x[name][y==1].mean(axis=0)-x[name][y==0].mean(axis=0))
                Y.append(1.)
            a=np.asarray(A)
            sc=np.maximum(.1,a.std(axis=0))
            a=a/sc
            w[name]=np.linalg.solve(a.T@a+len(a)*.1*np.eye(a.shape[1]),a.T@Y)/sc
        for h,x,y,em in test:
            row=dict(page=pages[h]['page'],fold=fold,training_pages=len(train),informative_pages=len(A))
            for name in w:
                j=np.argmax(x[name]@w[name])
                row[name]=int(y[j]);row[name+'_em']=int(em[j])
            rows.append(row)
    assert len(set(r['page'] for r in rows))==1000
    verified={r['page']:r for r in csv.DictReader((d/'verified.csv').open())}
    stats=[]
    for b in ['linear','projected','cite','form_linear_2','protect_pair']:
        x=np.array([r['pair'] for r in rows])
        y=np.array([r[b] if b in r else int(verified[r['page']][b]) for r in rows])
        z=x-y;lo,hi=paired_bootstrap(z)
        stats.append(dict(control=b,n=len(z),hits=x.sum(),baseline=y.sum(),wins=sum(z>0),losses=sum(z<0),gain=round(z.mean()*100,3),lo=round(lo*100,3),hi=round(hi*100,3),em=sum(r['pair_em'] for r in rows),base_em=sum(r[b+'_em'] if b in r else int(verified[r['page']][b+'_em']) for r in rows)))
    for name,data in [('oof.csv',stats),('oof_pages.csv',rows)]:
        with (d/name).open('w',newline='') as f:
            cw=csv.DictWriter(f,fieldnames=data[0]);cw.writeheader();cw.writerows(data)
if __name__=='__main__':main()
