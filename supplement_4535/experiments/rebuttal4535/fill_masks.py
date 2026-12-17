"""Exact original prompt and decoding for subset masks not previously generated."""
import sys,time,hashlib,json,traceback
from pathlib import Path
from PIL import Image
from qa_factor import decisions
def digest(p):return hashlib.sha256(p.encode()).hexdigest()
data=Path('data964')
pages={r['page']:r for r in map(json.loads,(data/'inputs.jsonl').read_text().splitlines())}
def fill(k,eng=None):
    rows=[r for r in map(json.loads,Path('results/diag_new/qa.jsonl').read_text().splitlines()) if r['model']==k and r['cohort']=='new964']
    dest=Path('results/repaired_masks')/k
    dest.mkdir(exist_ok=True,parents=True)
    total=0;need=0
    for r in rows:
        page=r['page'];path=dest/(digest(page)+'.json')
        if path.exists():continue
        cache={}
        for m,v in r['selection'].items():
            for n in (1,2):
                mask=tuple(sorted(v[f'top{n}']))
                a=r['answers'][m+'_'+str(n)]
                assert cache.setdefault(mask,a)==a
        masks=decisions(r)
        missing=sorted(set(map(tuple,masks.values()))-set(cache))
        need+=len(missing)
        if eng is None:continue
        p=pages[page];eng.q=p['question'];eng.blocks=p['blocks'];eng.page=page
        eng.idx=next(i for i,b in enumerate(eng.blocks) if b['type']=='I')
        with Image.open(data/eng.blocks[eng.idx]['image']) as pic:eng.im=pic.convert('RGB')
        for z in missing:cache[z]=eng.generate(z)
        answers={m:cache[tuple(z)] for m,z in masks.items()}
        record=dict(model=k,page=page,cohort='new964',answers=dict(answers,full=r['answers']['full']),new_masks=missing,policies=masks)
        tmp=path.with_suffix('.part');tmp.write_text(json.dumps(record));tmp.replace(path)
        total+=1
        if total%10==0:print(time.ctime(),k,total,need)
    print(k,'snapshot',len(rows),'generated',total,'missing masks at start',need)
if __name__=='__main__':
    if sys.argv[1]=='check':
        for k in ['qwen3vl8b','smolvlm2_22b']:fill(k)
    else:
        import qa_engine as eng
        with eng.torch.inference_mode():fill(eng.key,eng)
