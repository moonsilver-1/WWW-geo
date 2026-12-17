"""Paired output controls. Inputs from the previously frozen generated-draft experiment only."""
import json,hashlib,sys,time,traceback,os
from pathlib import Path
import torch
from PIL import Image
from engines import blocks_to_messages
from qa_engine import key,proc,model,smol,neutral,prepare_messages
from qa_candidates import picks
root=Path('data964')
def tag(p):return hashlib.sha256(p.encode()).hexdigest()
def predict(mask,style):
    keep=sorted(mask,reverse=style=='reverse')
    bb=[blocks[i] for i in keep]
    if style=='neutral':
        from PIL import ImageFilter
        bb=[b if i in keep else neutral(b) for i,b in enumerate(blocks)]
        ims=[im if idx in keep else im.filter(ImageFilter.GaussianBlur(12))]
    else:ims=[im] if idx in keep else None
    msgs=blocks_to_messages(bb,q)
    if style in ('breaks','extract'):
        for item in msgs[1]['content']:
            if item['type']=='text':item['text']=item['text']+'\n\n'
    if style=='extract':
        msgs[0]['content']='Use only the supplied evidence. Give just the short answer to the question, without citations. If the evidence does not contain the answer, reply exactly INSUFFICIENT EVIDENCE.'
    text=proc.apply_chat_template(prepare_messages(key,msgs),tokenize=False,add_generation_prompt=True,enable_thinking=False)
    enc=proc(text=[text],images=[ims] if smol and ims else ims,padding=True,return_tensors='pt').to('cuda')
    result=model.generate(**enc,max_new_tokens=128,do_sample=False)
    return proc.tokenizer.decode(result[0,enc.input_ids.shape[1]:],skip_special_tokens=True).strip(),text
dest=Path('results/probe')/key
dest.mkdir(exist_ok=True,parents=True)
pool=sorted((json.loads(t) for t in (root/'inputs.jsonl').read_text().splitlines()),key=lambda x:tag(x['page']))
pool=[x for x in pool if x['cohort']=='new964'][:100]
assert len(pool)==100
# deterministic shuffled processing order, no choice based on wins or losses
pool.sort(key=lambda x:tag('probe-'+x['page']))
fails=0
with torch.inference_mode():
    for p in pool:
        page=p['page']; name=tag(page)+'.json'
        out=dest/name
        if out.exists():continue
        try:
            t=time.time()
            r=json.loads((Path('results/qa')/key/name).read_text())
            assert r['page']==page and r['model']==key
            blocks=p['blocks'];q=p['question']
            idx=next(i for i,b in enumerate(blocks) if b['type']=='I')
            with Image.open(root/blocks[idx]['image']) as pic:im=pic.convert('RGB')
            policies=picks(r);outputs={};prompts={};cache={}
            for label,mask in policies.items():
                name0,n=label.rsplit('_',1)
                styles=['raw']
                if name0 in ['pairwise','contextcite']:
                    styles+=['breaks','extract','neutral']
                    if n=='2':styles.append('reverse')
                for style in styles:
                    key2=style,tuple(mask)
                    if key2 not in cache:
                        cache[key2]=predict(mask,style)
                    ans,render=cache[key2]
                    outputs[label+'_'+style]=ans
                    if name0=='pairwise' and n=='2':prompts[style]=render
            o=dict(page=page,model=key,policies=policies,answers=outputs,prompts=prompts,seconds=time.time()-t)
            tmp=out.with_suffix('.part');tmp.write_text(json.dumps(o));tmp.replace(out)
            print(time.strftime('%H:%M:%S'),page,len(cache),round(o['seconds'],2))
            fails=0
        except Exception:
            traceback.print_exc()
            fails+=1
            if fails>=2:raise
