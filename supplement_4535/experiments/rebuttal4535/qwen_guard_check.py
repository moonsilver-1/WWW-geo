from local_pair_fit import base,archive,choose,json,csv
import local_pair_fit as fit
from score_qa import score_answer,paired_bootstrap
fit.odd=True
out=base/'qa_audit/qwen_guard_check'
out.mkdir(exist_ok=True)
pages={p['page']:p for p in map(json.loads,(base/'pages.jsonl').read_text('utf8').splitlines())}
raw=archive('odd32_v1/odd_qwen_audit.tgz','results/odd32_v1/qwen3vl8b')
assert set(pages)==set(raw) and len(raw)==1000
extra=json.loads((out/'answers.json').read_text()) if (out/'answers.json').exists() else {}
todo={}
rows=[]
for k,r in sorted(raw.items()):
    p=pages[k]
    zs,ix=choose(p['question'],p['blocks'],r)
    assert list(zs[ix['cite'][7]])==r['masks']['guard_cite']
    z=list(zs[ix['0.00_uniform_0.125'][7]])
    match=next((m for m,v in r['masks'].items() if v==z),None)
    if not match:
        todo[k]=dict(mask=z,check=r['masks']['guard_cite'],revision=r['revision'])
        if k not in extra:continue
        assert extra[k]['mask']==z and extra[k]['check']==r['answers']['guard_cite']
    ans=r['answers'][match] if match else extra[k]['answer']
    hits=[int(score_answer(a,p['aliases'],p['statement'])['alias_hit']) for a in [ans,r['answers']['guard_cite']]]
    rows.append([k,z,r['masks']['guard_cite'],*hits])
(out/'todo.json').write_text(json.dumps(todo))
print(len(rows),len(todo),sum(x[-2] for x in rows),sum(x[-1] for x in rows))
if len(rows)==1000:
    with (out/'paired.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f)
        w.writerow(['page','pair_mask','cite_mask','pair_hit','cite_hit'])
        w.writerows(rows)
    d=[x[-2]-x[-1] for x in rows]
    print(d.count(1),d.count(-1),paired_bootstrap(d))
