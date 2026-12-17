"""Offline integrity and outcome checks. Run at the root of this supplement."""
from pathlib import Path
import json,sys,csv,hashlib
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'experiments/rebuttal4535'))
from score_qa import score_answer
d=root/'results/rebuttal4535'
def lines(path):return map(json.loads,(d/path).read_text('utf8').splitlines())
pages={r['page']:r for r in lines('pages.jsonl')}
assert len(pages)==len(set(r['url'] for r in pages.values()))==1000
q,s,i='qwen3vl8b','smolvlm2_22b','internvl3_2b'
for file,n in [('qa_audit/final/cubes.jsonl',1928),('measurements/odd32_v1.jsonl',2000),('measurements/drop.jsonl',372),('measurements/eight.jsonl',200),('measurements/short.jsonl',300)]:
 rows=list(lines(file))
 assert len(rows)==len({(r['model'],r['page']) for r in rows})==n
 assert all(r['page'] in pages for r in rows)
 if 'drop' not in file:
  expected=256 if 'eight' in file else 32 if 'odd32' in file else 64
  assert all(len(r['reference'])==len(r['whole'])==expected for r in rows)
 print(file,n)
for f,methods,expected in [
 ('qa_audit/final/qa.jsonl',['pairwise_2','contextcite_2','full'],{q:[572,732,978],s:[639,714,839]}),
 ('qa_audit/intern_final/qa.jsonl',['pairwise_2','contextcite_2','full'],{i:[460,458,694]}),
 ('measurements/odd32_v1.jsonl',['guard_pair','guard_cite','guard_add','full'],{q:[987,986,985,985],s:[975,973,974,940]})]:
 rows=list(lines(f))
 for model,target in expected.items():
  group=[r for r in rows if r['model']==model]
  assert len(group)==1000 and {r['page'] for r in group}==set(pages)
  hits=[sum(score_answer(r['answers'][m],pages[r['page']]['aliases'],pages[r['page']]['statement'])['alias_hit'] for r in group) for m in methods]
  assert hits==target,(hits,target)
  print(model,methods,hits)
for r in csv.DictReader((d/'annotation/selectors/summary.csv').open()):
 if r['group']=='undiscussed' and r['setting']=='standard' and r['metric']=='top1':
  assert int(r['n'])==65 and float(r['lo'])<=0<=float(r['hi'])
print('All checks passed')
