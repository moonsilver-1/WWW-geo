"""Diagnostic ceilings on reference cubes. Uses gold labels for scoring only, never as a QA method."""
import json,csv,sys
from pathlib import Path
import numpy as np
from collections import defaultdict
from itertools import combinations
from diagnose import anchors,rows
from selectors_qa import _ridge,train_states,_BITS
from extra_report import interval
def run(root):
    pages={p['page']:p for p in rows(root.parent.parent/'pages.jsonl')}
    stats=defaultdict(list)
    for r in rows(root/'cubes.jsonl'):
        a=anchors(pages[r['page']]);key=r['model']
        for span in ['whole','reference']:
            y=np.array(r[span])
            exact=y[63]-y[63^(1<<np.arange(5,-1,-1))]
            for n in (1,2):
                subsets=np.flatnonzero(_BITS.sum(1)==n)
                included=_BITS[subsets][:,sorted(a)].sum(1)>0
                def hit(s):
                    return included[s>=s.max()-1e-10].mean()
                def rec(metric,x):stats[key,span,n,metric].append(x)
                rec('exact_remove',hit(_BITS[subsets]@exact))
                rec('exact_retain',hit(y[subsets]))
                removes=[];retains=[]
                for seed in range(20):
                    ids=train_states(32,seed)
                    s,p,_=_ridge(y[ids],tuple(ids),2)
                    removes.append(hit(_BITS[subsets]@s[63]))
                    retains.append(hit(p[subsets]))
                rec('pair_remove_avg',np.mean(removes));rec('pair_retain_avg',np.mean(retains))
                rec('pair_remove_seed0',removes[0]);rec('pair_retain_seed0',retains[0])
                rec('difference',np.mean(retains)-np.mean(removes))
    with (root/'reference_diagnostic.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['model','span','k','rule','pages','mean','lo','hi'])
        for k,v in sorted(stats.items()):
            w.writerow([*k,*interval(v)])
            if k[2]==1:print(*k,len(v),round(100*np.mean(v),1))
if __name__=='__main__':run(Path(sys.argv[1]))
