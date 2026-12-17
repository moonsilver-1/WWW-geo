"""Offline decisions without gold labels. Retention optimizes predicted draft support."""
import numpy as np
import hashlib
from itertools import combinations
import selectors_qa as s
def picks(r):
    ids=tuple(s.train_states())
    assert r['states']==list(ids)
    seed=int.from_bytes(hashlib.sha256(r['page'].encode()).digest()[:8],'big')
    assert len(r['whole'])==len(ids)
    policy={m+'_'+str(n):sorted(r['selection'][m]['top'+str(n)]) for m in ('pairwise','contextcite','additive') for n in (1,2)}
    for span in ['whole','reference']:
        y=np.array(r[span])
        _,pred,_=s._ridge(y,ids,2)
        for n in (1,2):
            inds=list(combinations(range(6),n))
            scores=np.array([pred[sum(32>>i for i in c)] for c in inds])
            tied=np.flatnonzero(scores>=scores.max()-1e-10)
            chosen=np.random.default_rng([seed,n,4535]).choice(tied)
            policy[('retain' if span=='whole' else 'retainRef')+'_'+str(n)]=list(inds[chosen])
    return policy
