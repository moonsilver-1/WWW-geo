"""Offline paired evaluation of the common direct-answer prompt; labels stay outside inference."""
from pathlib import Path
import csv,sys,time,json,re,hashlib
from collections import defaultdict
import numpy as np
from score_qa import TAGS,score_answer,paired_bootstrap
root=Path('results/direct_smol_v1')
pages={r['page']:r for r in map(json.loads,Path('offline/pages.jsonl').read_text().splitlines())}
digest=lambda s:hashlib.sha256(s.encode()).hexdigest()
hold=set(sorted([p for p in pages if pages[p]['cohort']=='new964'],key=digest)[600:700])
assert len(hold)==100 and len(pages)==1000
def dump(f,rows):
    if not rows:return
    tmp=f.with_suffix('.tmp')
    with tmp.open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    tmp.replace(f)
def points(answer,p):
    d=score_answer(answer,p['aliases'],p['statement'])
    clean=TAGS.sub(' ',answer).strip()
    invalid=bool(re.fullmatch(r'(\((?:text|image|caption)\))?[\s:.-]*',clean,re.I))
    return d['alias_hit'],int(invalid),int(bool(d['abstain']) and not invalid),d['em'],d['f1']
def report(dest):
    dest.mkdir(parents=True,exist_ok=True)
    groups=defaultdict(dict);raw=[];counts={};templates=set()
    for track in ['holdout','fresh','fixed']:
        files=sorted((root/track).glob('*.json'));counts[track]=len(files)
        for path in files:
            row=json.loads(path.read_text())
            page=row['page'];p=pages[page];templates.add(row['prompt_hash'])
            assert digest(page)==path.stem and row['track']==track and row['model']=='smolvlm2_22b'
            assert set(row['answers'])==set(row['policies']) and len(row['answers'])==24
            if track=='holdout':assert page in hold
            oldPath=Path('results')/('holdout' if track=='holdout' or (track=='fresh' and page in hold) else 'qa')/'smolvlm2_22b'/path.name
            old=json.loads(oldPath.read_text()) if oldPath.exists() else None
            if track!='fresh':
                assert old and row['source_sha']==hashlib.sha256(oldPath.read_bytes()).hexdigest()
                if track=='holdout':assert all(row['policies'][m]==z for m,z in old['policies'].items())
            cache={};values={}
            for m,s in row['answers'].items():
                z=tuple(row['policies'][m]);assert cache.setdefault(z,s)==s
                if m not in ('full','none'):assert len(z)==int(m[-1]) and len(set(z))==len(z)
                values[m]=points(s,p)
                if old and m in old['answers']:values['old_'+m]=points(old['answers'][m],p)
                raw.append(dict(track=track,cohort=p['cohort'],page=page,method=m,hit=values[m][0],invalid=values[m][1],abstain=values[m][2]))
            assert len(cache)==row['unique_decodes']
            groups[track,p['cohort']][page]=values
            if track=='fresh' and page in hold:groups['fresh100','new964'][page]=values
    assert len(templates)<=1
    summary=[];pairs=[]
    for (track,cohort),data in sorted(groups.items()):
        methods=sorted(set.intersection(*(set(v) for v in data.values())))
        for m in methods:
            if m.startswith('old_'):continue
            a=np.array([v[m] for v in data.values()])
            summary.append(dict(track=track,cohort=cohort,method=m,n=len(a),hits=int(a[:,0].sum()),invalid=int(a[:,1].sum()),refusals=int(a[:,2].sum()),hit_rate=a[:,0].mean(),em=a[:,3].mean(),f1=a[:,4].mean()))
            controls=['old_'+m]
            if m in ('retainRef_1','retainRef_2'):
                controls.extend([k+m[-1] for k in ['contextciteRef_','additiveRef_','kernelshapRef_','pairwiseRef_','pairwise_']]+['full'])
            for control in controls:
                subset=[v for v in data.values() if control in v]
                if not subset:continue
                x=np.array([v[m] for v in subset]);y=np.array([v[control] for v in subset]);diff=x[:,0]-y[:,0]
                lo,hi=paired_bootstrap(diff)
                pairs.append(dict(track=track,cohort=cohort,method=m,control=control,n=len(diff),hits=int(x[:,0].sum()),control_hits=int(y[:,0].sum()),gain_pp=100*diff.mean(),lo=None if lo is None else 100*lo,hi=None if hi is None else 100*hi,wins=int((diff>0).sum()),losses=int((diff<0).sum()),invalid=int(x[:,1].sum()),control_invalid=int(y[:,1].sum())))
    dump(dest/'summary.csv',summary);dump(dest/'paired.csv',pairs);dump(dest/'by_page.csv',raw)
    (dest/'coverage.json').write_text(json.dumps(dict(counts=counts,prompt_hash=list(templates),time=time.ctime(),fresh100=len(groups['fresh100','new964'])),indent=2))
    print(time.ctime(),counts,'fresh100',len(groups['fresh100','new964']),flush=True)
    return counts==dict(holdout=100,fresh=1000,fixed=1000)
if __name__=='__main__':
    dest=root/('scores' if len(sys.argv)<2 else sys.argv[1])
    for i in range(288):
        if report(dest) or 'wait' not in sys.argv:break
        time.sleep(300)
