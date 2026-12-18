"""Count cached exact-ranking queries from existing partitions; no model fitting."""
import hashlib
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'results/www/qwen3vl8b_budget_runs.jsonl'
OUT = ROOT / 'results/www'


def main():
    parts = {}
    for line in SOURCE.read_text(encoding='utf8').splitlines():
        row = json.loads(line)
        key = row['budget'], row['seed']
        test = tuple(sorted(row['test_states']))
        assert parts.setdefault(key, test) == test
    assert len(parts) == 60
    rows = []
    for (budget, seed), test in sorted(parts.items()):
        eligible = [s for s in test if s.bit_count() >= 2]
        neighbors = {s ^ (1 << i) for s in eligible for i in range(6) if s & (1 << i)}
        rows.append({'budget': budget, 'seed': seed,
                     'n_potentially_selectable_test': len(eligible),
                     'ranking_only_cached_queries': len(neighbors),
                     'deletion_neighbor_states': sorted(neighbors)})
    summary = {}
    for budget in (16, 32, 48):
        values = [r['ranking_only_cached_queries'] for r in rows if r['budget'] == budget]
        summary[str(budget)] = {'mean': mean(values), 'min': min(values), 'max': max(values)}
    result = {
        'passed': True, 'computed_at': '2026-10-16',
        'scope': 'Combinatorial re-count on existing partitions; no new inference or KernelSHAP audit rerun',
        'definition': 'Union of one-present-unit-removal neighbor states of held-out configurations with at least two present units; current-state support omitted because it cancels in argmax removal-effect ranking. Across-configuration caching included. This count identifies rankings and does not test the positive-maximum-effect eligibility rule or measure exact effect magnitudes.',
        'source_budget_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        'auditor_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'summary': summary, 'runs': rows,
        'full_effect_cost_definition': 'Current support is required to recover effect magnitudes and test positive-effect eligibility; original full-effect union costs remain valid.'}
    audit_path = OUT / 'cost_baseline_prompt_20261015.json'
    audit = json.loads(audit_path.read_text(encoding='utf8'))
    assert result['source_budget_sha256'] == audit['source_sha256']['results/www/qwen3vl8b_budget_runs.jsonl']
    audit['ranking_only_cost_amendment'] = result
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False)+'\n', encoding='utf8')
    (OUT/'ranking_only_cost_20261016.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')
    report = OUT / 'cost_baseline_prompt_20261015.md'
    heading = '## Ranking-only cost amendment (2026-10-16)'
    text = report.read_text(encoding='utf8').split(heading)[0].rstrip()
    lines = ['', '', heading, '',
             'For rankings alone, current support cancels: argmax_i (A(x)-A(x^-i)) = argmin_i A(x^-i). Count only distinct deletion neighbors across the fixed test configurations with at least two present units.', '',
             '| B | Exact cached ranking-only queries (mean; range) |', '|---|---:|']
    for budget, value in summary.items():
        lines.append(f"| {budget} | {value['mean']:.2f}; {value['min']}–{value['max']} |")
    lines.extend(['', 'These counts cover ranking only. Recovering effect magnitudes and checking the positive-maximum-effect eligibility criterion also require current-state support, as counted in the original table. The same fixed20seed splits are used; no additional experiment or baseline fit was run.', ''])
    report.write_text(text+'\n'.join(lines), encoding='utf8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
