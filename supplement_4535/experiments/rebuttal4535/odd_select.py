"""Orthogonal odd-subset design. Frozen selection from 32 draft scores."""
import numpy as np
from itertools import combinations
from definition_form import structure
from draft_anchor import norm
from selectors_qa import _contextcite

ids=np.array([i for i in range(64) if i.bit_count()%2==1],dtype=int)
bits=((np.arange(64)[:,None] & (32>>np.arange(6)))!=0).astype(float)
x=2*bits-1
pairs=list(combinations(range(6),2))
X=np.column_stack([np.ones(64),x]+[x[:,i]*x[:,j] for i,j in pairs])
assert np.array_equal(X[ids].T@X[ids],32*np.eye(22))
pairids=np.array([(32>>i)+(32>>j) for i,j in pairs])
assert not set(pairids).intersection(ids)
def select(p,y,nref,draft):
    y=np.array(y,dtype=float)
    assert y.shape==(32,) and np.isfinite(y).all() and y.max()<=0
    b=X[ids].T@y/32
    main=X[:,:7]@b[:7]
    quad=X@b
    changes=quad-main
    form,links,risk=structure(p['question'],p['blocks'])
    core=np.array([sum(32>>j for j in z if form[j]) for z in pairs])
    valid=(core!=0) if any(form) else np.ones(15,dtype=bool)
    support=np.array([sum(2*links[j]-3*risk[j] for j in z if not form[j]) for z in pairs]) if any(form) else np.zeros(15)
    grounded=np.array([any(form[j] and norm(draft) in norm(p['blocks'][j].get('text','')) for j in z) for z in pairs])
    scale=max(y.std(),1e-8)
    coef,_,_=_contextcite(y,ids,int(nref))
    cite=bits@coef
    cite=(cite-cite.mean())*scale/max(cite[ids].std(),1e-8)
    choices={}
    for label,pred in [('add',main),('pair',quad),('cite',cite)]:
        effect=pred[pairids]-pred[core]
        safe=pred[pairids]-2*np.where((core>0)&~grounded,np.maximum(effect,0),0)
        for policy,score,ok in [
            ('guard',safe/scale+support,valid),('field',pred[pairids]/scale+support,valid),
            ('plain',pred[pairids],np.ones(15,dtype=bool))]:
            choices[policy+'_'+label]=list(pairs[np.argmax(np.where(ok,score,-np.inf))])
    return choices,dict(interaction_rms=float(np.mean(changes**2)**.5),scale=float(scale),fields=form)
