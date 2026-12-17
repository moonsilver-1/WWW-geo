"""Re-fit pairwise scores using an independent explicit polynomial design and linear solve."""
import json,sys,re
from collections import Counter
from itertools import combinations
from pathlib import Path
import numpy as np
from sklearn.model_selection import KFold
from score_qa import TAGS,score_answer
def matrix(states):
    return np.array([[1]+b+[b[i]*b[j] for i,j in combinations(range(6),2)] for b in states],float)
def fit(x,y,alpha):
    gram=x.T@x+np.diag([0]+[alpha]*21)
    return np.linalg.solve(gram,x.T@y)
if __name__=='__main__':
    root=Path(sys.argv[1]);counts=Counter();mx=0
    pages={p['page']:p for p in map(json.loads,(root.parent.parent/'pages.jsonl').read_text(encoding='utf8').splitlines())}
    for r in map(json.loads,(root/'qa.jsonl').read_text().splitlines()):
        p=pages[r['page']]
        states=[[1 if c=='1' else -1 for c in f'{s:06b}'] for s in r['states']]
        assert len(states)==len(set(r['states']))==32
        x=matrix(states);y=np.array(r['whole'])
        a=r['selection']['pairwise']
        losses=[]
        for alpha in [0.01,0.1,1,10]:
            loss=sum(np.square(x[va]@fit(x[tr],y[tr],alpha)-y[va]).mean() for tr,va in KFold(4,shuffle=True,random_state=20261008).split(x))
            losses.append((loss,alpha))
        if min(losses)[1]!=a['alpha']:counts['different_alpha']+=1
        beta=fit(x,y,a['alpha'])
        s=matrix(([1]*6,))@beta
        loo=matrix([[1 if j!=i else -1 for j in range(6)] for i in range(6)])@beta
        err=abs((s-loo)/2-a['scores']).max()
        mx=max(mx,err)
        counts['checked']+=1
        assert err<1e-8
        if p['cohort']!='new964':continue
        k=r['model']
        for m in ['pairwise','contextcite']:
            for n in (1,2):
                ans=r['answers'][m+'_'+str(n)]
                cleaned=TAGS.sub('',ans).strip()
                only=bool(re.fullmatch(r'(\((?:text|image|caption)\))?[\s:.-]*',cleaned,re.I))
                counts[k,m,n,'tagonly']+=only
                counts[k,m,n,'only_header_excluded_by_refusal']+=only and score_answer(ans,p['aliases'],p['statement'])['abstain']
    print('max_error',mx);print(dict(counts))
