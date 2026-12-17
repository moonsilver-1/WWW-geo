"""Question-conditioned evidence form, with matched linear and pairwise scoring.
No answer strings, source identifiers, page identifiers, or labels enter form scoring.
"""
import re
from itertools import combinations
import numpy as np
import selectors_qa as s
from draft_anchor import norm
STOP=set('a an the on of from this to in by at what which who was is for according does give page full name year and or listed list it are with as'.split())
def structure(question,blocks):
    words=set(norm(question).split())-STOP
    visual=bool(words & set('photo photograph picture image shown depicted chart graph flag'.split()))
    forms=[];links=[];risks=[]
    for b in blocks:
        if b['type']=='I':
            forms.append(0);links.append(2 if visual else 0);risks.append(0);continue
        text=b['text'].strip()
        w=norm(text).split()
        shared=words.intersection(w)
        # A short property heading, e.g. a field label followed by a value.
        field=len(w)>=2 and len(w)<=24 and w[0] in words and not set(w)<=set(norm(question).split()) and (
            ':' in text[:len(w[0])+2] or w[0] in norm(question).split()[:4])
        # Prefer an entity definition to a historical discussion of its name.
        defin=bool(shared and re.search(r'^[^.!?;]{1,145}\([^()]{2,90}\)[^.!?;]{0,110}\b(?:is|are|was|were)\b',text,re.I))
        # Compact biographical identity line. Require an identity request.
        identity=bool(words & {'who','artist','creator','author','person','founder','designer','painter'} and
                      re.match(r"^[^():;]{2,70}\([^()]{1,120}\)",text) and len(w)<30 and not set(w)<=set(norm(question).split()))
        forms.append(int((field or defin or identity) and not set(w)<=set(norm(question).split())))
        title=len(w)>0 and len(w)<=12 and set(w)<=set(norm(question).split())
        links.append(1.0 if title else len(shared)/max(1,len(words)))
        risks.append(int(bool(re.search(r'\b(?:formerly|originally|synonym|first described|formally described|previously|historically|obsolete|old name)\b',text,re.I))))
    return forms,links,risks
def choose(p,r):
    form,link,risk=structure(p['question'],p['blocks'])
    ids=tuple(r['states']);assert list(ids)==s.train_states()
    y=np.asarray(r['reference'])
    _,pair,_=s._ridge(y,ids,2)
    coef,_,_=s._contextcite(y,np.asarray(ids),r['n_reference_tokens'])
    lin=s._BITS@coef
    masks={}
    for k in (1,2):
        names=['form_pair','form_linear']
        if not any(form):
            for label,base in zip(names,['retainRef','contextciteRef']):
                masks[label+'_'+str(k)]=r['policies'][base+'_'+str(k)]
            continue
        candidates=list(combinations(range(6),k))
        states=[sum(32>>j for j in z) for z in candidates]
        for label,pred in zip(names,[pair,lin]):
            vals=pred[states]
            vals=(vals-vals.mean())/max(vals.std(),1e-9)
            def key(i):
                z=candidates[i]
                # A complementary block should supply subject/context, not competing history.
                context=sum(2*link[j]-3*risk[j] for j in z if not form[j])
                return max(form[j] for j in z),vals[i]+context
            masks[label+'_'+str(k)]=list(candidates[max(range(len(states)),key=key)])
    return masks,form
