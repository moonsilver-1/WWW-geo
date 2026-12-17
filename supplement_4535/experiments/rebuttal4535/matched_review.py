"""Exploratory replay. Three selectors, same answer verification, no new fitting."""
from pathlib import Path
import csv,json,hashlib,tarfile,sys
import numpy as np
from score_qa import score_answer,paired_bootstrap,tokens,TAGS,REFUSAL,norm
def choose(question_blocks,draft,masks,answers,k):
    # Only inputs observable at inference. No gold labels, URLs or source types.
    first='guard_'+k
    other='plain_'+k
    def text(s):return tokens(TAGS.sub(' ',s))
    target=text(draft)
    def match(s):return text(s)==target
    def contains(i):
        b=text(question_blocks[i].get('text',''))
        return any(b[j:j+len(target)]==target for j in range(len(b)-len(target)+1))
    usable=bool(target) and not REFUSAL.search(norm(draft))
    different=masks[first]!=masks[other]
    available=usable and different and any(contains(i) for i in masks[other])
    once=other if available and not any(contains(i) for i in masks[first]) else first
    retry=available and not match(answers[first])
    checked=other if retry and match(answers[other]) else first
    abstain=not text(answers[first]) or bool(REFUSAL.search(norm(answers[first])))
    retry_empty=abstain and different
    return dict(original=(first,0),one_pass=(once,0),verify=(checked,int(retry)),
                retry_empty=(other if retry_empty else first,int(retry_empty)))
def analyze(path,pages,out):
    if path.is_dir():rows=[json.loads(f.read_text()) for f in sorted(path.glob('*.json'))]
    else:
        with tarfile.open(path) as t:rows=[json.load(t.extractfile(f)) for f in t if f.isfile()]
    if not rows:return
    model=rows[0]['model']
    assert len({r['page'] for r in rows})==len(rows) and all(r['model']==model for r in rows)
    assert len({r['signature'] for r in rows})==1
    decisions=[]
    for r in rows:
        p=pages[r['page']]
        m,a=r['masks'],r['answers']
        assert len(m)==9 and all(len(set(z))==2 for z in m.values())
        assert len({(tuple(z),a[k]) for k,z in m.items()})==len(set(map(tuple,m.values())))
        assert len(r['states'])==32
        rec={'page':r['page'],'group':p['group']}
        for k in ['pair','add','cite']:
            for policy,(name,cost) in choose(p['blocks'],r['draft'],m,a,k).items():
                rec[policy+'_'+k]=(name,cost)
        decisions.append((rec,r))
    details=[]
    for rec,r in decisions:
        p=pages[r['page']]
        row=dict(page=r['page'],group=p['group'])
        for method,(name,cost) in list(rec.items())[2:]+[('full',('full',0))]:
            x=score_answer(r['answers'][name],p['aliases'],p['statement'])
            for metric in ['alias_hit','em','abstain']:row[method+'_'+metric]=int(x[metric])
            row[method+'_extra']=cost
            row[method+'_source']=name
        details.append(row)
    summary=[]
    vals=lambda name,metric:np.array([r[name+'_'+metric] for r in details],int)
    for policy in ['original','one_pass','verify','retry_empty']:
        for key in ['pair','add','cite']:
            name=policy+'_'+key
            controls=['original_'+key] if policy!='original' else []
            if key=='pair':controls += [policy+'_add',policy+'_cite','full']
            for control in controls:
                for metric in ['alias_hit','em']:
                    x,y=vals(name,metric),vals(control,metric)
                    z=x-y
                    lo,hi=paired_bootstrap(z)
                    summary.append(dict(model=model,n=len(rows),method=name,control=control,metric=metric,
                        hits=x.sum(),base=y.sum(),wins=sum(z>0),losses=sum(z<0),pp=z.mean()*100,
                        lo=lo*100 if lo is not None else '',hi=hi*100 if hi is not None else '',
                        extra=vals(name,'extra').sum(),base_extra=vals(control,'extra').sum()))
    out.mkdir(parents=True,exist_ok=True)
    for label,data in [('pages',details),('summary',summary)]:
        file=out/(model+'_'+label+'.csv')
        tmp=file.with_suffix('.part')
        with tmp.open('w',newline='',encoding='utf8') as fp:
            w=csv.DictWriter(fp,fieldnames=data[0]);w.writeheader();w.writerows(data)
        tmp.replace(file)
    print(model,len(rows))
    for s in summary:
        if s['metric']=='alias_hit' and s['method'].endswith('_pair'):print(*(s[f] for f in ['method','control','hits','base','wins','losses','extra','base_extra']))
if __name__=='__main__':
    base=Path(__file__).resolve().parents[2]/'results/rebuttal4535'
    if len(sys.argv)>1:
        data=Path('offline/pages.jsonl');out=Path('results/matched_review')
        paths=[Path(p) for p in sys.argv[1:]]
    else:
        data=base/'pages.jsonl';out=base/'qa_audit/matched_review'
        paths=[base/'qa_audit/odd32_v1/odd_qwen_audit.tgz']
    pages={p['page']:p for p in map(json.loads,data.read_text('utf8').splitlines())}
    assert len(pages)==1000
    for path in paths:analyze(path,pages,out)
