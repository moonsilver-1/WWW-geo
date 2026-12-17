"""Model-only inputs. Each comparison uses the same 32 queries and one shared draft."""
import sys,os,json,time,fcntl,traceback,hashlib
from pathlib import Path
import torch
from PIL import Image
from odd_select import bits,ids,select
from score_qa import TAGS
from vendor_inputs import reference_text
import qa_engine as eng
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

data=Path('data964')
out=Path('results/odd32_v1')/eng.key
out.mkdir(parents=True,exist_ok=True)
sha=lambda s:hashlib.sha256(s.encode()).hexdigest()
files=['odd_worker.py','odd_select.py','definition_form.py','qa_engine.py','vendor_inputs.py','selectors_qa.py']
signature=sha(''.join((Path('src')/f).read_text() for f in files))
assert signature==(out.parent/'protocol.sha').read_text().strip()
pool=sorted(map(json.loads,(data/'inputs.jsonl').read_text().splitlines()),key=lambda p:sha('odd32-v1:'+p['page']))
assert len(pool)==len(set(p['page'] for p in pool))==1000
def score(draft):
    def tokens(text):
        return eng.encode([eng.blocks],[eng.im],text).input_ids[0]
    prefix=tokens(None)
    full=tokens(draft)
    assert torch.equal(full[:len(prefix)],prefix)
    suffix=full[len(prefix):]
    ref=eng.proc.tokenizer(reference_text(eng.key,draft),add_special_tokens=False)['input_ids']
    assert ref and suffix[:len(ref)].tolist()==ref
    n=len(suffix)
    scores={}
    def batch(ss,img):
        kept=[[b for b,bit in zip(eng.blocks,bits[i]) if bit] for i in ss]
        enc=eng.encode(kept,[eng.im]*len(ss) if img else [],draft)
        assert (enc.input_ids[:,-n:]==suffix).all()
        enc=enc.to('cuda')
        logits=eng.model(**enc,use_cache=False,logits_to_keep=n+1).logits[:,-n-1:-1].float()
        v=torch.log_softmax(logits,-1).gather(2,enc.input_ids[:,-n:,None]).squeeze(2)
        return torch.stack([v[:,:len(ref)].mean(1),v.mean(1)],1).tolist()
    step=4
    for image in [False,True]:
        order=[int(i) for i in ids if bool(bits[i,eng.idx])==image]
        while order:
            ss=order[:step]
            try:
                vv=batch(ss,image)
                scores.update(zip(ss,vv));order=order[len(ss):]
            except torch.cuda.OutOfMemoryError:
                if step==1:raise
                step//=2
                torch.cuda.empty_cache()
    return dict(states=ids.tolist(),reference=[scores[i][0] for i in ids],whole=[scores[i][1] for i in ids],nref=len(ref),batch=step)
def one(p):
    eng.page=p['page'];eng.q=p['question'];eng.blocks=p['blocks']
    assert len(eng.blocks)==6 and sum(b['type']=='I' for b in eng.blocks)==1
    eng.idx=next(i for i,b in enumerate(eng.blocks) if b['type']=='I')
    with Image.open(data/eng.blocks[eng.idx]['image']) as im:eng.im=im.convert('RGB')
    full=eng.generate(range(6))
    draft=' '.join(TAGS.sub(' ',full).split()) or 'INSUFFICIENT EVIDENCE'
    scores=score(draft)
    masks,diagnostics=select(p,scores['reference'],scores['nref'],draft)
    cache={z:eng.generate(z) for z in sorted(set(map(tuple,masks.values())))}
    answers={k:cache[tuple(z)] for k,z in masks.items()}
    answers['full']=full
    return dict(page=eng.page,model=eng.key,revision=eng.rev,signature=signature,draft=draft,**scores,masks=masks,answers=answers,decodes=len(cache),**diagnostics)
errors=0
with torch.inference_mode():
    for p in pool:
        h=sha(p['page'])
        f=out/(h+'.json')
        if f.exists():continue
        if Path('locks/pause_odd32').exists():break
        with open('locks/odd32_'+eng.key+'_'+h,'a') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            if f.exists():continue
            t=time.monotonic()
            try:
                rec=one(p);rec['seconds']=round(time.monotonic()-t,3)
                tmp=f.with_suffix('.part')
                tmp.write_text(json.dumps(rec,allow_nan=False));tmp.replace(f)
                print(time.ctime(),p['page'],rec['seconds'],rec['decodes'],flush=True)
                errors=0
            except Exception:
                traceback.print_exc();print('FAILED',p['page'],flush=True)
                errors+=1
                if errors>=2:raise
print('complete pass',eng.key,time.ctime())
