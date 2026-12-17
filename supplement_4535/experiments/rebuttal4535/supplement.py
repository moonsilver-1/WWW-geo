"""Freeze samples for the extra controls using the input manifest alone."""
import json,hashlib,re
from pathlib import Path
def rank(r):
    return hashlib.sha256(('extra-4535-'+r['page']).encode()).digest()
def split8(blocks):
    options=[]
    for i,b in enumerate(blocks):
        if b['type']!='T':continue
        s=b['text']
        cuts=[m.start() for m in re.finditer(' ',s) if min(m.start(),len(s)-m.end())>=10]
        if not cuts:continue
        pos=min(cuts,key=lambda j:abs(2*j-len(s)))
        options.append((len(s),i,pos))
    if len(options)<2:return None
    cuts={i:p for _,i,p in sorted(options,reverse=True)[:2]}
    out=[]
    for i,b in enumerate(blocks):
        if i not in cuts:out.append(dict(b))
        else:
            s=b['text'];p=cuts[i]
            out.extend([dict(b,text=s[:p]),dict(b,text=s[p+1:])])
    for j,b in enumerate(out):b['tag']=j+1
    assert ' '.join(b.get('text','') for b in blocks)==' '.join(b.get('text','') for b in out)
    return out
def sample(rows):
    plan={}
    for group in sorted({r['group'] for r in rows if r['cohort']=='new964'}):
        subset=sorted([r for r in rows if r['cohort']=='new964' and r['group']==group],key=rank)
        eight=[r for r in subset if split8(r['blocks'])][:20]
        print(group,len(subset),len(eight))
        assert len(eight)==20 and len(subset)>=30
        for r in subset[:30]:plan[r['page']]=['drop','short']
        for r in eight:plan.setdefault(r['page'],[]).append('eight')
    for r in rows:
        if r['cohort']!='new964':plan[r['page']]=['drop']
    return plan
if __name__=='__main__':
    import sys
    from collections import Counter
    plan=sample([json.loads(x) for x in Path(sys.argv[1]).read_text(encoding='utf8').splitlines()])
    print(Counter(j for tasks in plan.values() for j in tasks))
    Path(sys.argv[2]).write_text(json.dumps(plan,indent=2))
