"""Prospective re-test on 100 questions with explicit boundaries and no gold input."""
import sys,hashlib,re,json,time,traceback
from pathlib import Path
import torch
from PIL import Image
import qa_engine as eng
from qa_factor import decisions
from selectors_qa import train_states,select_evidence
from score_qa import TAGS
from engines import blocks_to_messages
def bounded(*args,**kwargs):
    msgs=blocks_to_messages(*args,**kwargs)
    for j,x in enumerate(msgs[1]['content']):
        if j and x['type']=='text':x['text']='\n\n'+x['text']
    return msgs
eng.blocks_to_messages=bounded
def tag(p):return hashlib.sha256(p.encode()).hexdigest()
data=Path('data964')
pool=sorted((r for r in map(json.loads,(data/'inputs.jsonl').read_text().splitlines()) if r['cohort']=='new964'),key=lambda r:tag(r['page']))[600:700]
assert len(pool)==100
dest=Path('results/holdout')/eng.key
dest.mkdir(parents=True,exist_ok=True)
bad=0
with torch.inference_mode():
    for p in pool:
        page=p['page'];out=dest/(tag(page)+'.json')
        if out.exists():continue
        try:
            start=time.time()
            eng.page=page;eng.blocks=p['blocks'];eng.q=p['question']
            eng.idx=next(i for i,b in enumerate(eng.blocks) if b['type']=='I')
            with Image.open(data/eng.blocks[eng.idx]['image']) as pic:eng.im=pic.convert('RGB')
            full=eng.generate(range(6))
            draft=' '.join(TAGS.sub(' ',full).split()) or 'INSUFFICIENT EVIDENCE'
            states=train_states()
            scores=eng.score(draft,states)
            fit=select_evidence(scores['whole'],scores['n_response_tokens'],tie_seed=int(tag(page)[:16],16))
            r=dict(model=eng.key,page=page,cohort='new964',group=p['group'],draft=draft,selection=fit,states=states,**scores)
            masks=decisions(r)
            answers={'full':full};cache={}
            for m,v in masks.items():
                z=tuple(v)
                if z not in cache:cache[z]=eng.generate(v)
                answers[m]=cache[z]
            r.update(answers=answers,policies=masks,seconds=time.time()-start)
            tmp=out.with_suffix('.part')
            tmp.write_text(json.dumps(r,allow_nan=False));tmp.replace(out)
            print(time.ctime(),page,len(cache),round(r['seconds'],2));bad=0
        except Exception:
            traceback.print_exc();bad+=1
            if bad>=2:raise
