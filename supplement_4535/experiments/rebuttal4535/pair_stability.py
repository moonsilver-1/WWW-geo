"""Matched support fits and selection. No decoded subset answers used at inference."""
from itertools import combinations
from definition_form import structure
from draft_anchor import norm
import selectors_qa as s
import numpy as np

def predict(p,states,reference,n_tokens,draft):
    ids=tuple(states)
    assert list(ids)==s.train_states()
    y=np.array(reference)
    _,pair,_=s._ridge(y,ids,2)
    _,add,_=s._ridge(y,ids,1)
    coef,_,_=s._contextcite(y,np.asarray(ids),n_tokens)
    lin=s._BITS@coef
    # Orthogonal projection onto the constant + main effects of the SAME fit.
    projected=pair.mean()+s._X@(s._X.T@pair/64.)
    form,link,risk=structure(p['question'],p['blocks'])
    zs=[z for z in combinations(range(6),2) if not any(form) or any(form[j] for j in z)]
    context=np.array([sum(2*link[j]-3*risk[j] for j in z if not form[j]) for z in zs])
    cores=[tuple(j for j in z if form[j]) for z in zs]
    idx=np.array([sum(32>>j for j in z) for z in zs])
    single=np.array([sum(32>>j for j in z) for z in cores])
    anchored=np.array([any(norm(draft) in norm(p['blocks'][j].get('text','')) for j in z) for z in cores])
    out={}
    for label,pred in [('pair',pair),('projected',projected),('add',add),('cite',lin)]:
        if not any(form):
            for name in ['protect','stable','balanced','curvature','robust','influence','range','minimax']:
                out[name+'_'+label]=zs[pred[idx].argmax()]
            continue
        gain=pred[idx]-pred[single]
        standalone=pred[idx-single]-pred[0]
        interaction=gain-standalone
        scale=max(1e-8,pred[[i for i in range(64) if i.bit_count()==2]].std())
        raw=pred[idx]/scale
        # Preserve the core when the draft is unsupported. Score changes in
        # units of the original two-unit support dispersion.
        protect=raw-2*np.where(anchored,0.,np.maximum(gain,0.))/scale
        stable=raw-(gain+abs(gain))/scale
        balanced=protect-np.abs(interaction)/scale
        curvature=raw-np.abs(interaction)/scale
        # Propagate uncertainty in the other evidence bits through the
        # secondary unit's marginal. Additive fits have zero spread.
        spread=[];width=[]
        for z,primary in zip(zs,cores):
            secondary=sum(32>>j for j in z if j not in primary)
            absent=np.arange(64)[(np.arange(64)&secondary)==0]
            spread.append(np.std(pred[absent|secondary]-pred[absent]))
            width.append(np.ptp(pred[absent|secondary]-pred[absent]))
        spread=np.array(spread)
        robust=raw-2*spread/scale
        influence=raw-2*np.sqrt(interaction**2+spread**2)/scale
        width=np.asarray(width)
        # Extreme possible changes in secondary effects across all backgrounds.
        # No extra queries: all are predictions of the same fitted polynomial.
        width[width<1e-10]=0
        worst=raw-width/scale
        minimax=raw-np.where(anchored,0.,width)/max(1e-8,np.std(pred[idx]))
        for name,value in [('protect',protect),('stable',stable),('balanced',balanced),('curvature',curvature),('robust',robust),('influence',influence),('range',worst),('minimax',minimax)]:
            out[name+'_'+label]=zs[np.argmax(context+value)]
    return out
