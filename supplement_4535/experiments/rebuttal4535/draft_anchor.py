"""Frozen draft anchoring, same constraint for both fits. No gold data."""
import hashlib, itertools, json, re, time, sys, unicodedata, os
from pathlib import Path
import numpy as np
import selectors_qa as s
root=Path('results/direct_smol_v1')
out=root/'anchor_v1'
digest=lambda x:hashlib.sha256(x.encode()).hexdigest()
def norm(x):
    return ' '+' '.join(re.findall(r'\w+',unicodedata.normalize('NFKC',x).casefold()))+' '
def choose(r,p):
    d=norm(r['draft'])
    anchors=[i for i,b in enumerate(p['blocks']) if d.strip() and d!=' insufficient evidence ' and d in norm(b.get('text',''))]
    masks={}
    ids=tuple(r['states'])
    assert list(ids)==s.train_states()
    y=np.array(r['reference'])
    _,pred,_=s._ridge(y,ids,2)
    coef,_,_=s._contextcite(y,np.array(ids),r['n_reference_tokens'])
    for k in (1,2):
        candidates=[z for z in itertools.combinations(range(6),k) if set(z).intersection(anchors)]
        for method in ('retainRef','contextciteRef'):
            name=method+'_'+str(k)
            base=r['policies'][name]
            if not candidates or tuple(base) in candidates:
                masks[name]=base
            else:
                def key(c):
                    score=pred[sum(32>>i for i in c)] if method=='retainRef' else sum(coef[i] for i in c)
                    return score,digest(p['page']+str(c))
                masks[name]=list(max(candidates,key=key))
    return masks,anchors
def main():
    gpu=len(sys.argv)>1
    if gpu:
        assert len(sys.argv)==3
        import direct_qa as qa
    out.mkdir(exist_ok=True)
    pages={digest(p['page']):p for p in map(json.loads,open('data964/inputs.jsonl'))}
    assert len(pages)==1000
    new=sorted(h for h,p in pages.items() if p['cohort']=='new964')
    test=set(new[700:]);dev=set(new[600:700])
    assert len(test)==264
    if not gpu and not (out/'split.json').exists():
        assert not any((root/'fresh'/(h+'.json')).exists() for h in test)
        (out/'split.json').write_text(json.dumps(dict(test=sorted(test),dev=sorted(dev),frozen=time.ctime(),code=digest(Path(__file__).read_text()))))
    seen=set()
    for cycle in range(4320):
        missing=0;num=0
        for f in sorted((root/'fresh').glob('*.json')):
            dest=out/f.name
            if dest.exists():continue
            if f.name in seen:missing+=1;continue
            r=json.loads(f.read_text());p=pages[f.stem]
            assert p['page']==r['page'] and r['track']=='fresh'
            m,a=choose(r,p)
            cache={tuple(r['policies'][k]):v for k,v in r['answers'].items()}
            need=sorted(set(map(tuple,m.values()))-cache.keys())
            if need and not gpu:
                missing+=1;seen.add(f.name);continue
            if gpu and not need:continue
            if need:
                assert qa.template==r['prompt_hash'] and qa.eng.rev==r['revision']
                e=qa.eng;e.blocks=p['blocks'];e.q=p['question'];e.page=p['page']
                e.idx=next(i for i,b in enumerate(e.blocks) if b['type']=='I')
                with qa.Image.open(qa.root/e.blocks[e.idx]['image']) as im:e.im=im.convert('RGB')
                with qa.torch.inference_mode():
                    for z in need:cache[z]=e.generate(z)
            row=dict(page=r['page'],split='test' if f.stem in test else 'dev' if f.stem in dev else 'other',
                     policies=m,anchors=a,answers={k:cache[tuple(z)] for k,z in m.items()},extra_decodes=len(need),
                     prompt_hash=r['prompt_hash'],source=digest(f.read_text()))
            tmp=dest.with_suffix('.part'+str(os.getpid()));tmp.write_text(json.dumps(row));tmp.replace(dest);num+=1
        done=len(list(out.glob('*.json')))-1
        if num or cycle%10==0:print(time.ctime(),'complete',done,'pending_gpu',missing,'added',num,flush=True)
        if done==1000 or gpu:break
        time.sleep(20)
if __name__=='__main__':main()
