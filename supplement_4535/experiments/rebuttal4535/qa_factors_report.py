import csv,json,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from diagnose import anchors,rows
from qa_factor import decisions
from score_qa import score_answer
from extra_report import interval
def main(root):
    ps={r['page']:r for r in rows(root.parent.parent/'pages.jsonl')}
    metrics=defaultdict(list)
    for r in rows(root/'qa.jsonl'):
        if r['cohort']!='new964':continue
        p=ps[r['page']];a=anchors(p)
        d=decisions(r)
        for n in (1,2):
            hit={m[:-2]:int(bool(set(mask)&a)) for m,mask in d.items() if m.endswith('_'+str(n))}
            for name,h in hit.items():metrics[r['model'],n,name].append(h)
            for m,b in [('retainRef','pairwiseRef'),('retainRef','contextciteRef'),('retainRef','additiveRef'),('retainRef','retain'),('pairwiseRef','pairwise'),('retain','pairwise')]:
                metrics[r['model'],n,m+' minus '+b].append(hit[m]-hit[b])
    with (root/'anchor_factor.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['model','k','method','n','mean','lo','hi'])
        for k,v in sorted(metrics.items()):
            n,m,lo,hi=interval(v)
            w.writerow([*k,n,m,lo,hi])
            if 'minus' not in k[-1] or k[-1]=='retainRef minus contextciteRef':
                print(*k,n,round(100*m,1),round(100*lo,1),round(100*hi,1))
if __name__=='__main__':main(Path(sys.argv[1]))
