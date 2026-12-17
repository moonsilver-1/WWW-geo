"""Check evaluation masks, identical prompts, paired predictions, and recoverable misses."""
from pair_eval import *
from collections import Counter
from score_qa import TAGS
from itertools import combinations
from definition_form import structure
import selectors_qa as s
def run():
    plan=json.loads((d/'plan.json').read_text())
    assert plan['primary']=='protect_pair' and plan['code']==digest(Path('src/pair_stability.py').read_text())
    P={digest(p['page']):p for p in map(json.loads,open('offline/pages.jsonl'))}
    rows=[];summary=Counter();templates=set()
    for h,p in sorted(pages.items()):
        g=json.loads((grid/(h+'.json')).read_text())
        raw=json.loads((root/'fresh'/(h+'.json')).read_text())
        row=json.loads((dest/'ready'/(h+'.json')).read_text())
        templates.add(g['prompt'])
        assert p['page']==raw['page']==row['page']==g['page'] and g['revision']==raw['revision']
        form=structure(p['question'],p['blocks'])[0]
        candidate=[list(c) for c in combinations(range(6),2) if not any(form) or any(form[j] for j in c)]
        assert g['masks']==candidate and len(candidate)==len(g['answers'])
        answers=dict(zip(map(tuple,candidate),g['answers']))
        picks=predict(p,raw['states'],raw['reference'],raw['n_reference_tokens'],raw['draft'])
        picks.update({m:tuple(row['masks'][m]) for m in ('form_linear_2','form_pair_2')})
        # The risk-neutral cite variant should reproduce the published enhanced
        # linear comparator except possible numeric ties or fallback tie rules.
        summary['cite_mask_diff']+=int(picks['range_cite']!=picks['form_linear_2'])
        summary['cite_answer_diff']+=int(answers[picks['range_cite']]!=answers[picks['form_linear_2']])
        summary['pair_masks']+=len(candidate);summary['additional_decodes']+=g['extra']
        scores={z:score_answer(v,P[h]['aliases'],P[h]['statement']) for z,v in answers.items()}
        rec=dict(page=p['page'],group=p['group'],dev=int(h in dev),n_choices=len(candidate),oracle=max(v['alias_hit'] for v in scores.values()))
        for m in ('protect_pair','protect_projected','protect_add','protect_cite','form_linear_2','form_pair_2'):
            z=picks[m];sc=scores[z]
            rec[m]=sc['alias_hit'];rec[m+'_em']=sc['em'];rec[m+'_mask']='-'.join(map(str,z))
            summary[m+'_abstain']+=int(sc['abstain'])
            summary[m+'_empty_or_tag']+=int(not TAGS.sub('',answers[z]).strip())
        rows.append(rec)
    assert len(rows)==1000 and len(templates)==1
    for r in csv.DictReader((d/'all.csv').open()):
        if r['method'] not in rows[0]:continue
        assert sum(z[r['method']] for z in rows)==int(r['hit'])
        assert sum(z[r['baseline']] for z in rows)==int(r['base_hit'])
    for m in ('form_linear_2','protect_cite','protect_add','protect_projected','protect_pair'):
        summary[m+'_remaining_possible']=sum(z['oracle']-z[m] for z in rows)
    with (d/'verified.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    (d/'checks.json').write_text(json.dumps(summary,indent=2))
    print(summary)
if __name__=='__main__':run()
