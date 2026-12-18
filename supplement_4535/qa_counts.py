"""Paired page comparisons of the original citation QA and direct-answer protocols."""
from pathlib import Path
import csv,json,sys
import numpy as np
from scipy.stats import binomtest
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'experiments/rebuttal4535'))
from score_qa import score_answer,paired_bootstrap,write_csv
data=root/'results/rebuttal4535'
def rows(name):
    return map(json.loads,(data/name).read_text(encoding='utf8').splitlines())
def main(out):
    pages={p['page']:p for p in rows('pages.jsonl')}
    assert len(pages)==1000
    summary=[]
    for protocol,path,pairs in [
        ('citation','qa_audit/final/qa.jsonl',[('pairwise_1','contextcite_1'),('pairwise_2','contextcite_2')]),
        ('citation','qa_audit/intern_final/qa.jsonl',[('pairwise_1','contextcite_1'),('pairwise_2','contextcite_2')]),
        ('direct','measurements/odd32_v1.jsonl',[('guard_pair','guard_cite')])]:
        group={}
        for r in rows(path):
            scores=group.setdefault(r['model'],{})
            k=r['page']
            assert k not in scores
            scores[k]={m:score_answer(a,pages[k]['aliases'],pages[k]['statement']) for m,a in r['answers'].items()}
        for model,records in sorted(group.items()):
            assert set(records)==set(pages)
            for m,c in pairs:
                for metric in ('alias_hit','em'):
                    a,b,full=np.array([[records[k][j][metric] for j in [m,c,'full']] for k in sorted(pages)],dtype=int).T
                    d=a-b
                    wins,losses=int(sum(d>0)),int(sum(d<0))
                    lo,hi=paired_bootstrap(d)
                    summary.append(dict(protocol=protocol,model=model,method=m,control=c,metric=metric,
                        pages=len(d),pair_hits=a.sum(),cite_hits=b.sum(),full_hits=full.sum(),
                        both_hit=int(sum((a==1)&(b==1))),wins=wins,losses=losses,both_miss=int(sum((a==0)&(b==0))),
                        gain_pp=round(100*d.mean(),5),lo_pp=round(100*lo,5),hi_pp=round(100*hi,5),
                        mcnemar_p=binomtest(wins,wins+losses).pvalue if wins+losses else 1.))
    assert len(summary)==16
    out.parent.mkdir(parents=True,exist_ok=True)
    write_csv(out,summary)
    print(out)
if __name__=='__main__':main(root/'results'/'qa_counts.csv')
