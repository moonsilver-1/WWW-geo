"""Matched direct-answer generation. Never import target files, aliases or old answer strings as inputs."""
from pathlib import Path
import json,sys,time,os,fcntl,hashlib,traceback
import torch
from PIL import Image
from qa_factor import decisions
from selectors_qa import train_states,select_evidence
import qa_engine as eng
from score_qa import TAGS
assert eng.smol
SYSTEM="Answer the question using only the supplied evidence. Give only the shortest complete answer, without citations or explanations. If the evidence is insufficient, reply exactly INSUFFICIENT EVIDENCE."
def direct(blocks,q,answer=None):
    content=[dict(type='text',text='Evidence\n')]
    for b in blocks:
        if b['type']=='I':
            content.append(dict(type='image',image=b['image']))
            content.append(dict(type='text',text='\n\n'))
        else:content.append(dict(type='text',text=b['text']+'\n\n'))
    if not blocks:content.append(dict(type='text',text='(none)\n\n'))
    content.append(dict(type='text',text='Question: '+q+'\nGive only the answer.'))
    result=[dict(role='system',content=SYSTEM),dict(role='user',content=content)]
    if answer is not None:result.append(dict(role='assistant',content=answer))
    return result
eng.blocks_to_messages=direct
root=Path('data964')
out=Path('results/direct_smol_v1')
out.mkdir(exist_ok=True)
def tag(p):return hashlib.sha256(p.encode()).hexdigest()
def load(f):return json.loads(f.read_text())
pool=sorted(map(json.loads,(root/'inputs.jsonl').read_text().splitlines()),key=lambda x:tag(x['page']))
assert len(pool)==1000
hold=[x for x in pool if x['cohort']=='new964'][600:700]
assert len(hold)==100 and len(set(x['page'] for x in pool))==1000
template=tag(Path(__file__).read_text().split('eng.blocks_to_messages=direct')[0])
print('direct v1',template,SYSTEM)
def generate(mask,cache):
    z=tuple(sorted(mask))
    assert len(z)==len(set(z)) and set(z)<=set(range(6))
    if z not in cache:cache[z]=eng.generate(z)
    return cache[z]
def perform(track,p):
    page=p['page'];name=tag(page)+'.json'
    eng.page=page;eng.blocks=p['blocks'];eng.q=p['question']
    eng.idx=next(i for i,b in enumerate(eng.blocks) if b['type']=='I')
    with Image.open(root/eng.blocks[eng.idx]['image']) as source:eng.im=source.convert('RGB')
    cache={};rec=dict(page=page,model=eng.key,revision=eng.rev,cohort=p['cohort'],group=p['group'],track=track,prompt_hash=template)
    if track=='fresh':
        full=generate(range(6),cache)
        draft=' '.join(TAGS.sub(' ',full).split()) or 'INSUFFICIENT EVIDENCE'
        ids=train_states()
        scores=eng.score(draft,ids)
        selected=select_evidence(scores['whole'],scores['n_response_tokens'],tie_seed=int(tag(page)[:16],16))
        rec.update(draft=draft,states=ids,selection=selected,**scores)
        raw=rec
    else:
        src=Path('results')/('holdout' if track=='holdout' else 'qa')/eng.key/name
        raw=load(src)
        assert raw['model']==eng.key and raw['page']==page
        rec.update(source_sha=hashlib.sha256(src.read_bytes()).hexdigest())
    masks=decisions(raw)
    if track=='holdout':assert raw['policies']==masks
    for n in (1,2):masks['random_'+str(n)]=sorted(raw['selection']['random']['top'+str(n)])
    masks.update(full=list(range(6)),none=[])
    assert len(masks)==24
    answers={method:generate(mask,cache) for method,mask in masks.items()}
    rec.update(policies=masks,answers=answers,unique_decodes=len(cache))
    return rec
def job(track,subset):
    d=out/track;d.mkdir(exist_ok=True)
    errors=0
    for p in subset:
        page=p['page'];h=tag(page);f=d/(h+'.json')
        if f.exists():continue
        if track=='fixed' and not (Path('results/qa')/eng.key/f.name).exists():continue
        with open('locks/directv1_'+track+'_'+h,'a') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            if f.exists():continue
            try:
                start=time.time()
                rec=perform(track,p)
                rec['seconds']=round(time.time()-start,3)
                tmp=f.with_suffix('.part')
                tmp.write_text(json.dumps(rec,allow_nan=False))
                tmp.replace(f)
                print(time.strftime('%T'),track,page,rec['unique_decodes'],rec['seconds'])
                errors=0
            except Exception:
                traceback.print_exc();print('FAILED',page,track)
                errors+=1
                if errors>=2:raise
        if Path('locks/pause_direct').exists():sys.exit()
with torch.inference_mode():
    phases={'holdout':hold,'fresh100':hold,'fresh':pool,'fixed':pool}
    for phase in sys.argv[3:]:
        job('fresh' if phase=='fresh100' else phase,phases[phase])
print('completed pass',time.ctime())
