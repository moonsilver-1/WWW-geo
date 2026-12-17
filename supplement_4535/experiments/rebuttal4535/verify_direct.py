"""Independent replay of the frozen 100 validation rows using locally archived selections."""
from pathlib import Path
import csv,hashlib,json,re,sys
from collections import Counter
from score_qa import TAGS,score_answer
from qa_factor import decisions
from diagnose import anchors
HERE=Path(__file__).resolve().parents[2]/'results/rebuttal4535'
def load(path):return [json.loads(t) for t in path.read_text(encoding='utf8').splitlines()]
def verify(dest):
    pages={r['page']:r for r in load(HERE/'pages.jsonl')}
    old={r['page']:r for r in load(HERE/'qa_audit/status1832/holdout.jsonl') if r['model']=='smolvlm2_22b'}
    new=load(dest/'answers.jsonl')
    assert len(old)==len(new)==100 and set(old)=={r['page'] for r in new}
    assert len({r['prompt_hash'] for r in new})==1
    metrics=Counter();total=0
    for r in new:
        p=pages[r['page']];prev=old[r['page']]
        assert r['track']=='holdout' and r['model']==prev['model']
        masks=decisions(prev)
        assert masks==prev['policies']
        for n in [1,2]:masks['random_'+str(n)]=sorted(prev['selection']['random']['top'+str(n)])
        masks.update(full=list(range(6)),none=[])
        assert r['policies']==masks and set(r['answers'])==set(masks) and len(masks)==24
        cache={}
        for label,mask in masks.items():
            ans=r['answers'][label]
            assert cache.setdefault(tuple(mask),ans)==ans
            s=score_answer(ans,p['aliases'],p['statement'])
            metrics[label,'hit']+=s['alias_hit']
            metrics[label,'tag']+=int(bool(TAGS.search(ans)))
            metrics[label,'no_anchor_hit']+=int(not set(mask)&anchors(p))*s['alias_hit']
            metrics[label,'empty']+=int(not ans.strip())
            metrics[label,'no_answer']+=s['abstain']
        assert len(cache)==r['unique_decodes']
        total+=len(cache)
    check=[x for x in csv.DictReader((dest/'summary.csv').open()) if x['track']=='holdout']
    assert len(check)==24
    for x in check:
        assert int(x['hits'])==metrics[x['method'],'hit'] and int(x['n'])==100
    print('Verified 100 pages, 2400 outputs,',total,'unique decodes')
    print('Tags',sum(v for (m,k),v in metrics.items() if k=='tag'),'empty',sum(v for (m,k),v in metrics.items() if k=='empty'))
    for m in sorted(masks):print(m,*(metrics[m,k] for k in ['hit','no_answer','no_anchor_hit']))
if __name__=='__main__':verify(Path(sys.argv[1]))
