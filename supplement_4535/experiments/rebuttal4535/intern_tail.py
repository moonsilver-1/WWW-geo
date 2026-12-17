"""Model-only inputs. Each comparison uses the same 32 queries and one shared draft."""
import sys,os,json,time,fcntl,traceback,hashlib
from pathlib import Path
import torch
from PIL import Image
from odd_select import bits,ids,select
from score_qa import TAGS
from vendor_inputs import reference_text
from engines import blocks_to_messages
from vendor_inputs import prepare_messages,reference_text
from selectors_qa import train_states,state_bits,select_evidence
import re
from PIL import ImageFilter
from supplement import split8
from family_small import SmallReader,MODELS
from family_large import LargeReader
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

data=Path('data964')
sha=lambda s:hashlib.sha256(s.encode()).hexdigest()
files=['odd_worker.py','odd_select.py','definition_form.py','qa_engine.py','vendor_inputs.py','selectors_qa.py']
signature=sha(''.join((Path('src')/f).read_text() for f in files))
assert signature==(Path('results/odd32_v1')/'protocol.sha').read_text().strip()
pool=sorted(map(json.loads,(data/'inputs.jsonl').read_text().splitlines()),key=lambda p:sha('odd32-v1:'+p['page']))
assert len(pool)==len(set(p['page'] for p in pool))==1000

def encode(bs,images,answer=None):
    factory=direct if task=='odd32_v1' else blocks_to_messages
    return reader.encode([factory(b,q,answer) for b in bs],images,answer is None)

def generate(mask):
    return reader.generate(encode([[b for i,b in enumerate(blocks) if i in mask]],[im] if idx in mask else []))

def setup(p):
    global page,q,blocks,idx,im
    page,q,blocks=p['page'],p['question'],p['blocks']
    if task=='eight':blocks=split8(blocks)
    idx=next(i for i,b in enumerate(blocks) if b['type']=='I')
    with Image.open(data/blocks[idx]['image']) as pic:im=pic.convert('RGB')

def span(statement):
    prefix=encode([blocks],[im]).input_ids[0]
    full=encode([blocks],[im],statement).input_ids[0]
    assert torch.equal(full[:len(prefix)],prefix)
    suffix=full[len(prefix):]
    ref=reader.tokenizer(reference_text(key,statement),add_special_tokens=False)['input_ids']
    assert ref and suffix[:len(ref)].tolist()==ref
    return suffix,len(ref)

if sys.argv[1]=='check':
    from transformers import AutoProcessor
    for key in list(MODELS)+['pixtral12b','phi4vision15b']:
        try:
            base=Path('weights')/key
            if key in MODELS:
                reader=SmallReader.__new__(SmallReader)
                reader.processor=AutoProcessor.from_pretrained(base,local_files_only=True)
                reader.tokenizer=reader.processor.tokenizer
                reader.tokenizer.padding_side='left'
            else:reader=LargeReader(key,base,True)
            for task in ['odd32_v1','qa']:
                setup(pool[0])
                suffix,nref=span('The year was 1998.')
                for bs,images in [([[]],[]),([blocks],[im])]:
                    enc=encode(bs,images,'The year was 1998.')
                    assert torch.equal(enc.input_ids[0,-len(suffix):],suffix)
                    print('PASS',key,task,len(images),enc.input_ids.shape,nref)
        except Exception:traceback.print_exc()
    sys.exit()
def neutral(b):
    if b['type']=='I':return b
    filler='This section provides general background information about the general topic of this page and does not contain specific measurements, names, or specifications. '
    return dict(b,text=(filler*4)[:max(60,min(400,len(b['text'])))].rstrip())

def score(statement,states):
    suffix,nref=span(statement)
    n=len(suffix)
    odd=task=='odd32_v1'
    neg=list(map(neutral,blocks))
    blurred=im.filter(ImageFilter.GaussianBlur(12))
    scores={}
    step={'qwen25vl3b':4,'internvl3_2b':2}.get(key,1)
    def batch(ss):
        vs=[bits[i] if odd else (list(map(int,format(i,'08b'))) if len(blocks)==8 else state_bits(i)) for i in ss]
        bs=[[b if keep else z for b,z,keep in zip(blocks,neg,v) if keep or not odd] for v in vs]
        images=[im if v[idx] else blurred for v in vs if v[idx] or not odd]
        enc=encode(bs,images,statement)
        assert (enc.input_ids[:,-n:]==suffix).all()
        target=enc.input_ids[:,-n:,None].clone()
        logits=reader.logits(enc,n)
        v=torch.log_softmax(logits,-1).gather(2,target.to(logits.device)).squeeze(2)
        return torch.stack([v[:,:nref].mean(1),v.mean(1)],1).tolist()
    for image in ([False,True] if odd else [None]):
        order=[int(i) for i in states if not odd or bool(bits[i,idx])==image]
        while order:
            ss=order[:step]
            try:
                scores.update(zip(ss,batch(ss)))
                order=order[len(ss):]
            except torch.cuda.OutOfMemoryError:
                if step==1:raise
                step//=2
            if len(order) and order[0]==ss[0]:torch.cuda.empty_cache()
    d=dict(reference=[scores[i][0] for i in states],whole=[scores[i][1] for i in states],batch=step)
    if odd:return dict(**d,nref=nref,states=list(states))
    return dict(**d,n_reference_tokens=nref,n_response_tokens=n)

def odd_run(p):
    full=generate(range(6))
    draft=' '.join(TAGS.sub(' ',full).split()) or 'INSUFFICIENT EVIDENCE'
    scores=score(draft,ids.tolist())
    masks,diagnostics=select(p,scores['reference'],scores['nref'],draft)
    cache={z:generate(z) for z in sorted(set(map(tuple,masks.values())))}
    answers={k:cache[tuple(z)] for k,z in masks.items()}
    answers['full']=full
    return dict(signature=signature,draft=draft,**scores,masks=masks,answers=answers,decodes=len(cache),**diagnostics)
def qa():
    full=generate(range(6))
    draft=' '.join(re.sub(r'\[EV-[1-6]\]',' ',full).split()) or 'INSUFFICIENT EVIDENCE'
    states=train_states()
    scores=score(draft,states)
    picks=select_evidence(scores['whole'],scores['n_response_tokens'],tie_seed=int.from_bytes(hashlib.sha256(page.encode()).digest()[:8],'big'))
    answers={'full':full}
    cache={}
    for name,r in picks.items():
        for n in (1,2):
            mask=tuple(sorted(r['top'+str(n)]))
            if mask not in cache:cache[mask]=generate(mask)
            answers[name+'_'+str(n)]=cache[mask]
    return dict(answers=answers,draft=draft,states=states,selection=picks,decodes=len(cache)+1,**scores)
def load(name):
    return [json.loads(x) for x in (data/name).read_text().splitlines()]

key,task=sys.argv[1:3]
base=Path('weights')/key
rev=(base/'READY').read_text().strip()
assert rev==json.loads(Path('src/seven_registry.json').read_text())[key]['revision']
adapter=sha(''.join((Path('src')/s).read_text() for s in ['intern_tail.py','family_small.py','family_large.py','phi_sharding.py']))
dest=Path('results')/task/key
dest.mkdir(exist_ok=True,parents=True)
plan=json.loads(Path('offline/plan.json').read_text())
if task=='short':short={a['page']:a['aliases'][0][0] for a in map(json.loads,Path('offline/pages.jsonl').read_text().splitlines()) if a['cohort']=='new964'}
if task in ('cubes','eight'):targets={a['page']:a['statement'] for a in load('targets.jsonl')}
reader=(SmallReader if key in MODELS else LargeReader)(key,base)
errors=0
with torch.inference_mode():
    for r in reversed(pool[-250:]):
        if Path('locks/pause_tail').exists():break
        page=r['page']
        cohort='new964' if r['cohort'].startswith('new') else r['cohort']
        if task=='cubes' and cohort!='new964':continue
        if task not in ('odd32_v1','qa','cubes') and task not in plan.get(page,[]):continue
        out=dest/(sha(page)+'.json')
        if out.exists():continue
        lock=open('locks/internfull_'+sha(page),'a')
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:continue
        if out.exists():continue
        t=time.time()
        try:
            setup(r)
            if task=='odd32_v1':obj=odd_run(r)
            elif task=='drop':
                answers={'none':generate([]),'full':generate(range(6))}
                for j in range(6):
                    answers[f'only_{j}']=generate([j])
                    answers[f'drop_{j}']=generate([i for i in range(6) if i!=j])
                obj=dict(answers=answers,batch=1)
            elif task=='short':obj=score(short[page],list(range(64)))
            elif task in ('cubes','eight'):

                obj=score(targets[page],list(range(2**len(blocks))))
            else:obj=qa()
            obj.update(adapter=adapter,model=key,revision=rev,page=page,group=r['group'],cohort=cohort,seconds=round(time.time()-t,3))
            tmp=out.with_suffix('.part')
            tmp.write_text(json.dumps(obj,allow_nan=False))
            tmp.replace(out)

            print(time.ctime(),task,page,obj['seconds'],obj['batch'])
            errors=0
        except Exception:
            traceback.print_exc()
            errors+=1
            if errors>=2:raise
