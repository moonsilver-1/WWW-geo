"""Plan masks on CPU. Decode only missing subsets on a free GPU."""
from pathlib import Path
import sys,json,time,os
from draft_anchor import root,digest,out
from definition_form import choose
dest=root/'definition_v2'
dest.mkdir(exist_ok=True)
pages={digest(p['page']):p for p in map(json.loads,open('data964/inputs.jsonl'))}
split=json.load(open(out/'split.json'))
dev=[digest(json.loads(x)['page']) for x in open(root/'compact_v1/matched.jsonl')]
assert len(set(dev))==602 and not set(dev).intersection(split['test'])
freeze=dict(test=split['test'],development=dev,code=digest(Path('src/definition_form.py').read_text()),runner=digest(Path(__file__).read_text()),primary='form_pair_2 vs contextciteRef_2 alias_hit',ablation='form_linear_2 vs form_pair_2')
def check():
    path=dest/'freeze.json'
    if not path.exists():
        assert not any((root/'fresh'/(h+'.json')).exists() for h in split['test'])
        path.write_text(json.dumps(freeze))
    assert json.loads(path.read_text())==freeze
def save(path,r):
    tmp=path.with_suffix('.tmp'+str(os.getpid()));tmp.write_text(json.dumps(r));tmp.replace(path)
def plan():
    for sub in ['ready','pending']:(dest/sub).mkdir(exist_ok=True)
    seen={p.stem for d in ['ready','pending'] for p in (dest/d).glob('*.json')}
    for f in sorted((root/'fresh').glob('*.json')):
        h=f.stem
        if h in seen:continue
        p=pages[h];r=json.loads(f.read_text())
        assert p['page']==r['page'] and r['track']=='fresh'
        masks,form=choose(p,r)
        cache={}
        for m,z in r['policies'].items():assert cache.setdefault(tuple(z),r['answers'][m])==r['answers'][m]
        answers={m:cache[tuple(z)] for m,z in masks.items() if tuple(z) in cache}
        missing=sorted(set(map(tuple,masks.values()))-cache.keys())
        save(dest/('pending' if missing else 'ready')/f.name,dict(page=p['page'],masks=masks,form=form,answers=answers,missing=missing,source=digest(f.read_text()),prompt=r['prompt_hash'],revision=r['revision']))
def remaining():
    return [p for p in (dest/'pending').glob('*.json') if not (dest/'ready'/p.name).exists()]
def run():
    assert len(sys.argv)==3
    import direct_qa as qa
    e=qa.eng
    for f in sorted(remaining(),key=lambda f:(f.stem not in dev,f.stem)):
        r=json.loads(f.read_text());p=pages[f.stem]
        assert r['prompt']==qa.template and r['revision']==e.rev and r['page']==p['page']
        e.blocks=p['blocks'];e.q=p['question'];e.page=p['page']
        e.idx=next(i for i,b in enumerate(e.blocks) if b['type']=='I')
        with qa.Image.open(qa.root/e.blocks[e.idx]['image']) as im:e.im=im.convert('RGB')
        with qa.torch.inference_mode():
            for z in r['missing']:
                prior=root/'form_v1'/'ready'/f.name
                ans=None
                if prior.exists():
                    old=json.loads(prior.read_text())
                    assert old['source']==r['source'] and old['prompt']==r['prompt']
                    ans=next((old['answers'][m] for m,v in old['masks'].items() if v==z),None)
                if ans is None:ans=e.generate(z)
                for m,mask in r['masks'].items():
                    if mask==z:r['answers'][m]=ans
        assert set(r['answers'])==set(r['masks'])
        save(dest/'ready'/f.name,r)
        print(time.ctime(),r['page'],len(r['missing']),flush=True)
if __name__=='__main__':
    check()
    if sys.argv[1]=='plan':
        plan();print(len(list((dest/'ready').glob('*.json'))),len(remaining()))
    else:run()
