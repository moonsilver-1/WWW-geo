"""One frozen 32-query sample, two spans, two pairwise decision rules and matched baselines."""
import numpy as np,hashlib
from qa_candidates import picks
from selectors_qa import select_evidence
def decisions(r):
    masks=picks(r)
    seed=int.from_bytes(hashlib.sha256(r['page'].encode()).digest()[:8],'big')
    choices=select_evidence(r['reference'],int(r['n_reference_tokens']),tie_seed=seed)
    for k in ['contextcite','additive','pairwise','kernelshap']:
        for n in [1,2]:
            masks[k+'Ref_'+str(n)]=sorted(choices[k]['top'+str(n)])
    for n in [1,2]:masks['kernelshap_'+str(n)]=sorted(r['selection']['kernelshap']['top'+str(n)])
    return masks
