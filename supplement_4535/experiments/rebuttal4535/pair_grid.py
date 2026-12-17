"""Evaluation-only exhaustive completions under frozen form constraint."""
from definition_run import *
from itertools import combinations
import direct_qa as qa
check()
grid=root/'pair_grid'
grid.mkdir(exist_ok=True)
e=qa.eng
for n,h in enumerate(sorted(pages,key=lambda x:(x not in dev,x)),1):
    f=grid/(h+'.json')
    if f.exists():continue
    p=pages[h]
    row=json.loads((dest/'ready'/f.name).read_text())
    assert row['prompt']==qa.template and row['revision']==e.rev and row['page']==p['page']
    form=row['form']
    zs=[z for z in combinations(range(6),2) if not any(form) or any(form[j] for j in z)]
    cache={}
    for sub in ['fresh','definition_v2/ready','fixed','form_v1/ready','anchor_v1','holdout']:
        prev=root/sub/f.name
        if not prev.exists():continue
        old=json.loads(prev.read_text())
        assert old['page']==p['page'] and old.get('prompt',old.get('prompt_hash'))==qa.template
        if 'revision' in old:assert old['revision']==e.rev
        for m,z in old.get('masks',old.get('policies')).items():
            cache.setdefault(tuple(z),old['answers'][m])
    e.blocks=p['blocks'];e.q=p['question'];e.page=p['page']
    e.idx=next(i for i,b in enumerate(e.blocks) if b['type']=='I')
    with qa.Image.open(qa.root/e.blocks[e.idx]['image']) as im:e.im=im.convert('RGB')
    missing=[z for z in zs if z not in cache]
    with qa.torch.inference_mode():
        for z in missing:cache[z]=e.generate(z)
    save(f,dict(page=p['page'],prompt=qa.template,revision=e.rev,masks=zs,answers=[cache[z] for z in zs],extra=len(missing)))
    if n%20==0 or n==602:print(time.ctime(),n,flush=True)
print('complete',len(list(grid.glob('*.json'))))
