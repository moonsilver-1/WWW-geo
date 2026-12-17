"""Evaluate a new policy against observed identical masks. Bound missing outcomes by 0 and 1."""
from pathlib import Path
import csv,sys,json
from collections import defaultdict
from qa_factor import decisions
from score_qa import score_answer
from diagnose import rows
def missing(root):
    ps={p['page']:p for p in rows(root.parent.parent/'pages.jsonl')}
    stats=defaultdict(list);requests=defaultdict(dict)
    for r in rows(root/'qa.jsonl'):
        if r['cohort']!='new964':continue
        p=ps[r['page']];key=r['model']
        cache={}
        for m,v in r['selection'].items():
            for n in (1,2):
                mask=tuple(sorted(v[f'top{n}']))
                ans=r['answers'][m+'_'+str(n)]
                assert cache.setdefault(mask,ans)==ans
        d=decisions(r)
        todo=set()
        for lbl,z in d.items():
            if tuple(z) in cache:
                ans=cache[tuple(z)];h=score_answer(ans,p['aliases'],p['statement'])['alias_hit']
            else:
                h=None;todo.add(tuple(z))
            stats[key,lbl].append(h)
        if todo:requests[key][p['page']]=sorted(todo)
    for k,q in requests.items():print(k,len(q),sum(map(len,q.values())))
    (root/'missing.json').write_text(json.dumps(requests))
    with (root/'bounds.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['model','policy','pages','unknown','min_rate','max_rate'])
        for k,v in sorted(stats.items()):
            n=len(v);u=v.count(None);a=v.count(1)
            w.writerow([*k,n,u,a/n,(a+u)/n])
            if k[-1].startswith(('contextciteRef','retainRef','retain_')):print(k,n,u,a,round(100*a/n,1),round(100*(a+u)/n,1))
if __name__=='__main__':missing(Path(sys.argv[1]))
