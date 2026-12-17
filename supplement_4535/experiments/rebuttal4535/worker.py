import os, time, sys, json, hashlib, fcntl, re, traceback, inspect
from pathlib import Path
import torch
from PIL import Image,ImageFilter
from transformers import AutoProcessor,AutoModelForImageTextToText,Qwen3VLForConditionalGeneration
from engines import blocks_to_messages
from vendor_inputs import prepare_messages,reference_text
from selectors_qa import train_states,state_bits,select_evidence
key=sys.argv[1]
extra=len(sys.argv)>3 and sys.argv[3]=='extra'
if extra:
    from supplement import split8
    if os.getenv('GPU_FRACTION'):torch.cuda.set_per_process_memory_fraction(float(os.environ['GPU_FRACTION']))
smol=key=='smolvlm2_22b'
base=Path('weights')/key
rev=(base/'READY').read_text()
assert rev==json.loads(Path('src/model_registry.json').read_text())[key]['revision']
proc=AutoProcessor.from_pretrained(base,local_files_only=True)
proc.tokenizer.padding_side='left'
if not smol:
    proc.image_processor.min_pixels=256*28*28
    proc.image_processor.max_pixels=768*28*28
model=(AutoModelForImageTextToText if smol else Qwen3VLForConditionalGeneration).from_pretrained(base,dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).to('cuda').eval()
print('loaded',key,rev)
import faulthandler
if not smol:
    torch.backends.cuda.enable_cudnn_sdp(False)
    print('attention',model.config._attn_implementation,proc.image_processor.size)
    patch=model.model.visual.patch_embed
    conv=patch.proj
    assert conv.kernel_size==conv.stride and conv.padding==(0,0,0) and conv.groups==1
    assert conv.dilation==(1,1,1)
    weight=conv.weight.flatten(1)
    # The vendor encoder applies one nonoverlapping Conv3d kernel per pre-cut
    # patch. Flattening the kernel yields exactly the same linear map.
    def project(hidden_states):
        return torch.nn.functional.linear(hidden_states.reshape(-1,weight.size(1)).to(weight.dtype),weight,conv.bias)
    with torch.inference_mode():
        check=torch.randn(8,weight.size(1),device='cuda',dtype=torch.bfloat16)
        cpu=torch.nn.functional.conv3d(check.cpu().float().view(8,*conv.weight.shape[1:]),
            conv.weight.cpu().float(),None if conv.bias is None else conv.bias.cpu().float(),stride=conv.stride).flatten(1)
        torch.testing.assert_close(project(check).cpu().float(),cpu,atol=0.01,rtol=0.006)
    patch.forward=project
    print('patch linear verified')
fast=smol and os.getenv('VISION_CACHE')=='1'
if fast:
    import copy
    original=type(proc.image_processor).__call__
    cached={}
    def reuse(self,images,*args,**kwargs):
        if not caching:return original(self,images,*args,**kwargs)
        size=len(images)
        if size not in cached:
            cached[size]=original(self,[[im]]*size,*args,**kwargs)
        return copy.copy(cached[size])
    type(proc.image_processor).__call__=reuse
caching=False
def neutral(b):
    if b['type']=='I':return b
    filler='This section provides general background information about the general topic of this page and does not contain specific measurements, names, or specifications. '
    return dict(b,text=(filler*4)[:max(60,min(400,len(b['text'])))].rstrip())
def encode(bs,images,answer=None):
    texts=[proc.apply_chat_template(prepare_messages(key,blocks_to_messages(b,q,answer)),tokenize=False,add_generation_prompt=answer is None,enable_thinking=False) for b in bs]
    return proc(text=texts,images=([[i] for i in images] if smol else images) if images else None,padding=True,return_tensors='pt')
def generate(mask):
    bs=[b for i,b in enumerate(blocks) if i in mask]
    enc=encode([bs],[im] if idx in mask else []).to('cuda')
    out=model.generate(**enc,max_new_tokens=128,do_sample=False)
    return proc.tokenizer.decode(out[0,enc.input_ids.shape[1]:],skip_special_tokens=True).strip()
def score(statement,states):
    global caching
    prefix=encode([blocks],[im]).input_ids[0]
    ids=encode([blocks],[im],statement).input_ids[0]
    assert torch.equal(ids[:len(prefix)],prefix)
    suffix=ids[len(prefix):]
    ref=proc.tokenizer(reference_text(key,statement),add_special_tokens=False)['input_ids']
    n=len(suffix)
    assert ref and suffix[:len(ref)].tolist()==ref,(ref,suffix)
    neg=list(map(neutral,blocks))
    blurred=im.filter(ImageFilter.GaussianBlur(12))
    if fast:
        cached.clear()
        pair=encode([blocks,blocks],[blurred,im]).to('cuda')
        features=model.get_image_features(pair.pixel_values.repeat(2,1,1,1,1),pair.pixel_attention_mask.repeat(2,1,1,1)).chunk(4,dim=0)
    def batch(ss,optimized):
        global caching
        bits=[list(map(int,format(i,'08b'))) for i in ss] if len(blocks)==8 else list(map(state_bits,ss))
        bs=[[b if keep else z for b,z,keep in zip(blocks,neg,v)] for v in bits]
        caching=optimized
        try:enc=encode(bs,[im if v[idx] else blurred for v in bits],statement)
        finally:caching=False
        if optimized:
            enc.pop('pixel_values')
            enc.pop('pixel_attention_mask',None)
            enc['image_hidden_states']=torch.cat([features[v[idx]] for v in bits],dim=0)
        assert (enc.input_ids[:,-n:]==suffix).all()
        enc=enc.to('cuda')
        logits=model(**enc,use_cache=False,logits_to_keep=n+1).logits[:,-n-1:-1].float()
        lp=torch.log_softmax(logits,-1).gather(2,enc.input_ids[:,-n:,None]).squeeze(2)
        return torch.stack([lp.mean(1),lp[:,:len(ref)].mean(1)],1).tolist()
    step=4
    vals=[]
    while len(vals)<len(states):
        try:
            ss=states[len(vals):len(vals)+step]
            result=batch(ss,fast)
            if fast and not vals and os.getenv('CHECK_CACHE'):
                direct=batch(ss,False)
                delta=max(abs(x-y) for a,b in zip(result,direct) for x,y in zip(a,b))
                print('CACHE_DELTA',delta)
                assert delta<0.002
            vals.extend(result)
        except torch.cuda.OutOfMemoryError:
            if step==1:raise
            step//=2
            torch.cuda.empty_cache()
    return dict(whole=[x[0] for x in vals],reference=[x[1] for x in vals],n_response_tokens=n,n_reference_tokens=len(ref),batch=step)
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
errors=0
with torch.inference_mode():
    data=Path('data964' if Path('data964/validated').exists() else 'data')
    rows=load('inputs.jsonl')
    if extra:
        plan=json.loads(Path('offline/plan.json').read_text())
        rows=[r for r in rows if r['page'] in plan]
        short={a['page']:a['aliases'][0][0] for a in map(json.loads,Path('offline/pages.jsonl').read_text().splitlines()) if a['cohort']=='new964'}
    rows.sort(key=lambda r:hashlib.sha256(r['page'].encode()).digest())
    targets=None
    for r in rows:
        page=r['page']
        cohort='new964' if r['cohort'].startswith('new') else r['cohort']
        for task in (plan[page] if extra else (['cubes','qa'] if cohort=='new964' else ['qa'])):
            tag=hashlib.sha256(page.encode()).hexdigest()
            d=Path('results')/task/key
            d.mkdir(exist_ok=True,parents=True)
            out=d/(tag+'.json')
            if out.exists():continue
            with open(f'locks/{task}_{key}_{tag}','a') as lock:
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                if out.exists():continue
                t=time.time()
                if not smol:faulthandler.dump_traceback_later(45,repeat=False)
                try:
                    blocks=r['blocks'];q=r['question']
                    if task=='eight':blocks=split8(blocks)
                    idx=next(i for i,b in enumerate(blocks) if b['type']=='I')
                    with Image.open(data/blocks[idx]['image']) as pic:im=pic.convert('RGB')
                    if task=='drop':
                        answers={'none':generate([]),'full':generate(range(6))}
                        for j in range(6):
                            answers[f'only_{j}']=generate([j])
                            answers[f'drop_{j}']=generate([i for i in range(6) if i!=j])
                        obj=dict(answers=answers,batch=1)
                    elif task=='short':obj=score(short[page],list(range(64)))
                    elif task in ('cubes','eight'):
                        if targets is None:targets={a['page']:a['statement'] for a in load('targets.jsonl')}
                        obj=score(targets[page],list(range(2**len(blocks))))
                    else:obj=qa()
                    obj.update(model=key,revision=rev,page=page,group=r['group'],cohort=cohort,seconds=round(time.time()-t,3))
                    tmp=out.with_suffix('.part')
                    tmp.write_text(json.dumps(obj,allow_nan=False))
                    tmp.replace(out)
                    if not smol:faulthandler.cancel_dump_traceback_later()
                    print(time.strftime('%H:%M:%S'),task,page,obj['seconds'],obj['batch'],torch.cuda.max_memory_allocated()//1024**2)
                    errors=0
                except Exception:
                    traceback.print_exc()
                    print('FAILED',task,page)
                    errors+=1
                    if errors>=3:raise
                if not extra and Path('locks/switch'+sys.argv[2]).exists():sys.exit(0)
