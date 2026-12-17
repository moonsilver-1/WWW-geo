"""Rank proposed subsets from the same 32 draft queries. Never read generated subset answers."""
import numpy as np
from draft_anchor import norm,digest
import selectors_qa as s
STOP=set('a an the on of from this to in by at what which who was is for according does give page full name'.split())
def pick(p,draft,states,reference,n_tokens,policies):
    assert states==s.train_states()
    y=np.asarray(reference)
    _,pair,_=s._ridge(y,tuple(states),2)
    coef,_,_=s._contextcite(y,np.asarray(states),n_tokens)
    linear=s._BITS@coef
    q=set(norm(p['question']).split())-STOP
    d=norm(draft)
    txt=[norm(b.get('text','')) for b in p['blocks']]
    hits={j for j,t in enumerate(txt) if d.strip() and d!=' insufficient evidence ' and d in t}
    visual=bool(q.intersection({'flag','photo','photograph','picture','image','shown','pictured','depicted','chart','graph'}))
    answer=set(d.split())-STOP
    result={}
    for k in (1,2):
        suffix='_'+str(k)
        base={tuple(policies[m+span+suffix]) for m in ('contextcite','additive','kernelshap') for span in ('','Ref')}
        pool=base|{tuple(policies['retain'+span+suffix]) for span in ('','Ref')}
        def rank(z):
            ids=sorted(z)
            all_ids=np.array([i for i in range(64) if i.bit_count()==k])
            def standard(pred):
                vals=pred[all_ids]
                return (pred-vals.mean())/max(vals.std(),1e-9)
            a,b=standard(pair),standard(linear)
            def features(mask):
                idx=sum(32>>j for j in mask)
                words=' '.join(txt[j] for j in mask).split()
                coverage=len(q.intersection(words))/max(1,len(q))
                anchored=bool(hits.intersection(mask))
                length=len(words)
                compact=coverage-.25*np.log1p(length) if anchored else 0.
                if k==2:
                    # A partial repeat can introduce a rival entity. Image cost
                    # must not vanish solely because it has no text tokens.
                    image=any(p['blocks'][j]['type']=='I' for j in mask)
                    rival=any(answer.intersection(txt[j].split()) for j in mask if j not in hits)
                    compact=coverage+float(anchored)-float(anchored and rival)
                    if image and not visual:compact-=.25
                    anchored=visual and image
                return anchored,compact,a[idx],b[idx],digest(p['page']+str(mask))
            return {mask:features(mask) for mask in ids}
        feats=rank(pool)
        for label,candidates in [('compact',pool),('linear_shared',pool),('linear_only',base),('pair_only',pool),('unblended',pool)]:
            def key(z):
                anchor,c,pa,li,t=feats[z]
                if label=='pair_only':return (pa,t)
                # Top-2 uses a fixed equal-weight ensemble of standardized
                # scores to damp uncertainty in pair interaction estimates.
                support=li if label.startswith('linear') else pa
                if label=='compact' and k==2:support=(pa+li)/2
                return (anchor,c+support,t)
            result[label+suffix]=list(max(candidates,key=key))
    return result
