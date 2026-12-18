"""Read-only decomposition of existing complete cubes; no model inference.

Independent incidence least squares is checked against a Walsh projection.
Full-cube calibrated quantities are oracle reconstruction diagnostics, not
held-out selection methods. All source files are hash-checked before and after.
"""
from pathlib import Path
from itertools import product, combinations
import csv
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/www/decomposition_audit_20261015'
MODELS = ('qwen3vl8b', 'internvl35_8b', 'smolvlm2_22b', 'pixtral12b', 'phi4vision15b')
STATES = list(product((-1, 1), repeat=6))
X = np.asarray(STATES)
INDEX = {state: k for k, state in enumerate(STATES)}
SUBSETS = [s for k in range(7) for s in combinations(range(6), k)]
SI = {s: k for k, s in enumerate(SUBSETS)}
W = np.column_stack([np.prod(X[:, s], axis=1) if s else np.ones(64) for s in SUBSETS])
PLUS = np.array([[INDEX[tuple(1 if j == i else state[j] for j in range(6))]
                  for i in range(6)] for state in STATES])
MINUS = np.array([[INDEX[tuple(-1 if j == i else state[j] for j in range(6))]
                   for i in range(6)] for state in STATES])
EDGES = [(k, PLUS[k, i], i) for k, state in enumerate(STATES) for i in range(6) if state[i] == -1]
D = np.zeros((192, 64))
for k, (lo, hi, _) in enumerate(EDGES):
    D[k, lo], D[k, hi] = -.5, .5
DPINV = np.linalg.pinv(D)
assert np.linalg.matrix_rank(D) == 63
assert np.max(np.abs(W.T @ W - 64 * np.eye(64))) < 1e-12


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def norm2(field):
    return float(np.mean(np.sum(field ** 2, axis=1)))


def gradient(potential):
    return .5 * (potential[PLUS] - potential[MINUS])


def incidence_projection(field):
    values = np.array([field[lo, i] for lo, _, i in EDGES])
    potential = DPINV @ values
    return gradient(potential)


def walsh_projection(field):
    coef = W.T @ field / 64
    potential_coef = np.zeros(64)
    for subset in SUBSETS[1:]:
        potential_coef[SI[subset]] = np.mean([coef[SI[tuple(j for j in subset if j != i)], i]
                                             for i in subset])
    return gradient(W @ potential_coef)


def decisions(field, target):
    chosen, hits, regret = [], [], []
    for k, state in enumerate(X):
        present = np.flatnonzero(state > 0)
        if len(present) < 2 or np.max(target[k, present]) <= 1e-12:
            continue
        scores = field[k, present]
        selected = present[np.isclose(scores, scores.max(), atol=1e-10, rtol=0)]
        good = np.isclose(target[k, selected], target[k, present].max(), atol=1e-10, rtol=0)
        chosen.append(tuple(int(i) for i in selected))
        hits.append(float(good.mean()))
        regret.append(float(target[k, present].max() - target[k, selected].mean()))
    return {'sets': chosen, 'n': len(hits),
            'accuracy': float(np.mean(hits)) if hits else None,
            'regret': float(np.mean(regret)) if hits else None}


def main():
    hashes, rows, coverage = {}, [], []
    checks = {'incidence_walsh_max_abs': 0., 'decomposition_max_abs': 0.,
              'optimal_calibration_max_abs': 0., 'normal_equations_max_abs': 0.,
              'projection_idempotence_max_abs': 0.}
    for model in MODELS:
        path = ROOT / f'results/www/{model}.jsonl'
        vp = ROOT / f'results/www/{model}_validation.json'
        hashes[str(path.relative_to(ROOT))], hashes[str(vp.relative_to(ROOT))] = sha(path), sha(vp)
        validation = json.loads(vp.read_text(encoding='utf-8'))
        assert validation['passed'] and validation['complete_cohort']
        assert validation['source_sha256'] == sha(path)
        raw = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
        assert len(raw) == 1152 and not any(r.get('error') for r in raw)
        bykey = {(r['page'], tuple(r['state'])): r for r in raw}
        assert len(bykey) == len(raw)
        for page in sorted({r['page'] for r in raw}):
            rr = [bykey[(page, s)] for s in STATES]
            assert len({r['statement'] for r in rr}) == 1
            valid = sum(r.get('parse_ok') is True for r in rr)
            coverage.append({'model': model, 'page': page, 'split': rr[0]['split'],
                             'support_states': 64, 'valid_credit_states': valid,
                             'included_complete_credit': valid == 64})
            if valid != 64:
                continue
            credit = np.array([r['p'] for r in rr], dtype=float)
            assert credit.shape == (64, 6) and np.isfinite(credit).all()
            assert ((0 <= credit) & (credit <= 1)).all()
            h = np.column_stack([credit[PLUS[:, i], i] for i in range(6)])
            ph = incidence_projection(h)
            wh = walsh_projection(h)
            checks['incidence_walsh_max_abs'] = max(checks['incidence_walsh_max_abs'], float(np.max(np.abs(ph - wh))))
            hc = h - h.mean(axis=0)
            H2, Rh = norm2(hc), norm2(h - ph)
            values = np.array([h[lo, i] - ph[lo, i] for lo, _, i in EDGES])
            checks['normal_equations_max_abs'] = max(checks['normal_equations_max_abs'], float(np.max(np.abs(D.T @ values))))
            checks['projection_idempotence_max_abs'] = max(checks['projection_idempotence_max_abs'], float(np.max(np.abs(incidence_projection(ph) - ph))))
            for channel in ('A_j', 'A_reference'):
                a = np.array([r[channel] for r in rr], dtype=float)
                target = gradient(a)
                dc = target - target.mean(axis=0)
                T2, q = norm2(dc), float(np.mean(np.sum(hc * dc, axis=1)))
                alpha = max(0., q / H2) if H2 > 1e-12 else 0.
                b = target.mean(axis=0) - alpha * h.mean(axis=0)
                g, pg = alpha * h + b, alpha * ph + b
                total, inconsistency, alignment = norm2(g - target), norm2(g - pg), norm2(pg - target)
                checks['decomposition_max_abs'] = max(checks['decomposition_max_abs'], abs(total - inconsistency - alignment))
                assert np.isclose(inconsistency, alpha ** 2 * Rh, atol=1e-12, rtol=1e-9)
                expected = T2 - max(0., q) ** 2 / H2 if H2 > 1e-12 else T2
                checks['optimal_calibration_max_abs'] = max(checks['optimal_calibration_max_abs'], abs(total - expected))
                if H2 > 1e-12 and T2 > 1e-12:
                    assert total / T2 + 1e-9 >= Rh / H2
                before, after = decisions(g, target), decisions(pg, target)
                raw_before, raw_after = decisions(h, target), decisions(ph, target)
                assert before['n'] == after['n'] == raw_before['n'] == raw_after['n']
                row = {'model': model, 'page': page, 'split': rr[0]['split'], 'channel': channel,
                       'H2': H2, 'T2': T2, 'credit_variable': H2 > 1e-12,
                       'support_effect_variable': T2 > 1e-12,
                       'alpha': alpha, 'offsets': b.tolist(), 'raw_inconsistency': Rh,
                       'kappa': Rh / H2 if H2 > 1e-12 else None,
                       'effect_error': total, 'inconsistency': inconsistency, 'alignment': alignment,
                       'total_over_T2': total / T2 if T2 > 1e-12 else None,
                       'inconsistency_over_T2': inconsistency / T2 if T2 > 1e-12 else None,
                       'alignment_over_T2': alignment / T2 if T2 > 1e-12 else None,
                       'fraction_error_removed': inconsistency / total if total > 1e-12 else None,
                       'eligible_states': before['n'], 'calibrated_accuracy_before': before['accuracy'],
                       'calibrated_accuracy_after': after['accuracy'],
                       'calibrated_changed_topsets': sum(x != y for x, y in zip(before['sets'], after['sets'])),
                       'raw_accuracy_before': raw_before['accuracy'], 'raw_accuracy_after': raw_after['accuracy'],
                       'raw_changed_topsets': sum(x != y for x, y in zip(raw_before['sets'], raw_after['sets'])),
                       'calibrated_regret_before': before['regret'], 'calibrated_regret_after': after['regret']}
                rows.append(row)
    summary = []
    for model in MODELS:
        for channel in ('A_j', 'A_reference'):
            for split in ('all_initial', 'transfer', 'development'):
                cov = [r for r in coverage if r['model'] == model and (split == 'all_initial' or r['split'] == split)]
                rr = [r for r in rows if r['model'] == model and r['channel'] == channel and (split == 'all_initial' or r['split'] == split)]
                vv = [r for r in rr if r['credit_variable'] and r['support_effect_variable']]
                entry = {'model': model, 'channel': channel, 'split': split, 'n_support_pages': len(cov),
                         'n_complete_paired_pages': len(rr), 'n_complete_varying_pages': len(vv),
                         'n_zero_alpha_varying_pages': sum(r['alpha'] == 0 for r in vv)}
                for name in ('total_over_T2', 'inconsistency_over_T2', 'alignment_over_T2', 'fraction_error_removed', 'kappa',
                             'calibrated_accuracy_before', 'calibrated_accuracy_after', 'raw_accuracy_before', 'raw_accuracy_after'):
                    values = [r[name] for r in vv if r[name] is not None]
                    entry['mean_' + name] = float(np.mean(values)) if values else None
                    entry['median_' + name] = float(np.median(values)) if values else None
                entry['eligible_states_varying'] = sum(r['eligible_states'] for r in vv)
                entry['calibrated_changed_topsets_varying'] = sum(r['calibrated_changed_topsets'] for r in vv)
                entry['raw_changed_topsets_varying'] = sum(r['raw_changed_topsets'] for r in vv)
                summary.append(entry)
    assert all(v < 1e-9 for v in checks.values()), checks
    for name, value in hashes.items():
        assert sha(ROOT / name) == value, name
    result = {'passed': True,
              'protocol': 'Existing initial 18-page cohort; complete 64-state credit cubes; every six-component present-endpoint field; two score spans.',
              'normalization': 'T^2=sum_i Var_x[Delta_i A(x)]; mean normalized total equals mean normalized inconsistency plus mean normalized alignment on same pages.',
              'calibration': 'Full-cube oracle alpha=max(0,<h-Eh,DA-EDA>/H^2); b=E DA-alpha E h. Projection P uses credit only; offsets and scale use all measured support.',
              'projection': '192 unique half-flip incidence edges, Moore-Penrose least squares; independently checked with complete Walsh basis.',
              'selection_role': 'Full-cube descriptive diagnostic only; tie-averaged top-1 over >=2 present units with positive maximum measured effect; not a budgeted or held-out method.',
              'summary_population': 'Complete paired cubes with H^2>1e-12 and T^2>1e-12; excluded/constant cubes remain explicit in coverage/rows and existing selection archives.',
              'source_sha256': hashes, 'script_sha256': sha(Path(__file__)), 'checks': checks,
              'coverage': coverage, 'rows': rows, 'summary': summary}
    OUT.with_suffix('.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    with OUT.with_suffix('.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0])); writer.writeheader(); writer.writerows(summary)
    lines = ['# Existing-data error decomposition audit', '',
             'All quantities below are full-cube reconstruction diagnostics after shared nonnegative-scale/unit-offset calibration. Each number is a page mean normalized by the varying support-effect energy T². Projection removes the inconsistency term exactly; the remaining alignment term is measured against support. These are not held-out method results.', '',
             '| Model | Span | Complete varying / transfer pages | Total | Inconsistency | Alignment after projection | Calibrated accuracy before → after |',
             '|---|---|---:|---:|---:|---:|---:|']
    for s in summary:
        if s['split'] != 'transfer': continue
        lines.append(f"| {s['model']} | {s['channel']} | {s['n_complete_varying_pages']}/{s['n_support_pages']} | {s['mean_total_over_T2']:.4f} | {s['mean_inconsistency_over_T2']:.4f} | {s['mean_alignment_over_T2']:.4f} | {s['mean_calibrated_accuracy_before']:.4f} → {s['mean_calibrated_accuracy_after']:.4f} |")
    lines += ['', '## Independent checks', '```json', json.dumps(checks, indent=2), '```', '',
              'The calibrated selected set can change after projection; the squared-error theorem does not establish an accuracy improvement. Per-page decisions and model means are recorded in JSON. Complete all-initial and development summaries are in CSV/JSON.']
    OUT.with_suffix('.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
