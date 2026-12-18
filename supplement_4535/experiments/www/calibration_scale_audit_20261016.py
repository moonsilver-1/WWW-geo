"""Summarize raw geometry and calibration scales from audited existing fields."""
from pathlib import Path
import hashlib
import json
import csv
import math
import statistics

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'results/www/decomposition_audit_20261015.json'
source = json.loads(SOURCE.read_text(encoding='utf-8'))
assert source['passed']
for relative, expected in source['source_sha256'].items():
    assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == expected, relative
rows = []
checks = {'scale_identity': 0., 'optimal_normalized_scale': 0.}
for r in source['rows']:
    if not (r['credit_variable'] and r['support_effect_variable']):
        continue
    lam = r['alpha'] * math.sqrt(r['H2'] / r['T2'])
    checks['scale_identity'] = max(checks['scale_identity'], abs(r['inconsistency_over_T2'] - lam**2*r['kappa']))
    checks['optimal_normalized_scale'] = max(checks['optimal_normalized_scale'], abs(r['total_over_T2'] - (1-lam**2)))
    if r['split'] == 'transfer':
        rows.append({**r, 'normalized_scale': lam})
assert max(checks.values()) < 1e-9
summary = []
for model in dict.fromkeys(r['model'] for r in rows):
    for channel in ('A_j', 'A_reference'):
        rr = [r for r in rows if r['model'] == model and r['channel'] == channel]
        entry = {'model': model, 'channel': channel, 'n': len(rr), 'zero_scale': sum(r['alpha']==0 for r in rr)}
        for k in ('alpha','normalized_scale','kappa','total_over_T2','inconsistency_over_T2','alignment_over_T2'):
            entry['mean_'+k] = statistics.mean(r[k] for r in rr)
        entry['mean_variation_explained'] = statistics.mean(1-r['total_over_T2'] for r in rr)
        summary.append(entry)
out = ROOT/'results/www/calibration_scale_audit_20261016.json'
out.write_text(json.dumps({'passed':True,'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
    'checks':checks,'population':'Same complete varying transfer fields as decomposition Table 1; page means; no new inference.',
    'definitions':{'alpha':'raw best nonnegative scale in half-support-effect units per credit point',
    'normalized_scale':'alpha*H/T = rho_plus for the optimal calibration',
    'kappa':'uncalibrated R(h)/H^2; same raw field for both scoring spans',
    'identity':'per page: R(g*)/T^2 = normalized_scale^2*kappa; mean of products, not product of means'},
    'summary':summary,'rows':rows},indent=2),encoding='utf-8')
with out.with_suffix('.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
print(json.dumps({'passed':True,'checks':checks,'summary':summary},indent=2))
