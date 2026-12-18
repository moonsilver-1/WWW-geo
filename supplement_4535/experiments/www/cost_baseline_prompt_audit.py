"""Reconstruct query counts, KernelSHAP scores, and prompt wording from archives.

No inference, network requests, or stored experimental results are modified.
KernelSHAP is independently solved by eliminating its efficiency constraint,
instead of the archived evaluator's augmented KKT system.
"""
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path
import ast
import csv
import hashlib
import json
import math
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/www'
STATES = list(product((-1, 1), repeat=6))
X = np.array(STATES)
Z = (X + 1) / 2
NAMES = ['qwen3vl8b', 'internvl35_8b', 'smolvlm2_22b', 'pixtral12b',
         'phi4vision15b', 'qwen3vl8b_multisite', 'smolvlm2_22b_multisite']
SOURCES = {}


def read(path):
    path = ROOT / path
    SOURCES[str(path.relative_to(ROOT)).replace('\\', '/')] = hashlib.sha256(path.read_bytes()).hexdigest()
    return path.read_text(encoding='utf-8')


def jsonl(path):
    return [json.loads(line) for line in read(path).splitlines()]


def literal_constants(path, names):
    tree = ast.parse(read(path))
    result = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in names:
                    result[target.id] = ast.literal_eval(node.value)
    assert set(result) == set(names)
    return result


def closure(indices):
    indices = set(indices)
    return indices | {s ^ (1 << i) for s in indices for i in range(6) if s & (1 << i)}


def descriptive(values):
    return {'mean': float(np.mean(values)), 'min': int(min(values)), 'max': int(max(values))}


def kernel_reconstruction(y, run):
    train = np.array(run['train_states'])
    k = Z[train].sum(axis=1).astype(int)
    internal = (k > 0) & (k < 6)
    z = Z[train][internal]
    weights = np.array([5 / (math.comb(6, int(s)) * s * (6-s)) for s in k[internal]])
    delta = y[63] - y[0]
    design = z[:, :5] - z[:, 5, None]
    target = y[train][internal] - y[0] - z[:, 5] * delta
    first = np.linalg.lstsq(np.sqrt(weights[:, None]) * design,
                            np.sqrt(weights) * target, rcond=None)[0]
    coef = np.r_[first, delta-first.sum()]
    assert abs(coef.sum()-delta) < 1e-10
    hits, regrets, retained, eligible = [], [], [], []
    for s in run['test_states']:
        present = np.flatnonzero(X[s] == 1)
        if len(present) < 2:
            continue
        effects = np.array([(y[s]-y[s ^ (1 << (5-i))])/2 for i in present])
        if effects.max() <= 1e-12:
            continue
        eligible.append(s)
        ranks = coef[present]
        chosen = np.flatnonzero(np.abs(ranks-ranks.max()) <= 1e-10)
        hits.append(np.mean(np.abs(effects[chosen]-effects.max()) <= 1e-10))
        regrets.append((effects.max()-effects[chosen].mean()) / np.std(y))
        pairs = list(combinations(range(len(present)), 2))
        pair_scores = np.array([ranks[a]+ranks[b] for a, b in pairs])
        winners = [pairs[i] for i in np.flatnonzero(np.abs(pair_scores-pair_scores.max()) <= 1e-10)]
        retained.append((np.mean([y[(1 << (5-present[a])) | (1 << (5-present[b]))]
                                  for a, b in winners])-y[0]) / np.std(y))
    pred = y[0] + Z @ coef
    return {'selection_accuracy': float(np.mean(hits)) if hits else None,
            'normalized_regret': float(np.mean(regrets)) if regrets else None,
            'top2_support': float(np.mean(retained)) if retained else None,
            'prediction_nmse': float(np.mean((y[run['test_states']]-pred[run['test_states']])**2)/np.var(y))
                               if np.var(y) > 1e-12 else None,
            'n_eligible_states': len(eligible)}


def main():
    runs = []
    cubes = {}
    analyses = {}
    for model in NAMES:
        raw = jsonl(f'results/www/{model}.jsonl')
        lookup = {(r['page'], tuple(r['state'])): r for r in raw}
        pages = sorted({r['page'] for r in raw})
        assert len(lookup) == len(raw) == len(pages)*64
        for page in pages:
            for channel in ('A_j', 'A_reference'):
                cubes[model, page, channel] = np.array([lookup[page, s][channel] for s in STATES])
        current = jsonl(f'results/www/{model}_budget_runs.jsonl')
        analysis = json.loads(read(f'results/www/{model}_analysis.json'))
        assert analysis['budget_archive']['sha256'] == SOURCES[f'results/www/{model}_budget_runs.jsonl']
        assert analysis['validation']['passed'] and analysis['validation']['complete_cohort']
        assert analysis['validation']['source_sha256'] == SOURCES[f'results/www/{model}.jsonl']
        analyses[model] = analysis
        runs.extend(dict(r, archive_model=model) for r in current)
    early = jsonl('paper/archive/loose_files/realpage_baseline_runs.jsonl')
    for model in ('qwen3b', 'internvl3-2b'):
        dev = jsonl(f'results/realweb/eaq_{model}.jsonl')
        transfer = jsonl(f'results/realweb_extension/extension_{model}.jsonl')
        lookup = {(r['page'], tuple(r['state'])): r for r in dev+transfer if 'error' not in r}
        for page in sorted({r['page'] for r in early if r['engine'] == model}):
            cubes[model, page, 'A_j'] = np.array([lookup[page, s]['A_j'] for s in STATES])
    runs.extend(dict(r, archive_model=r['engine'], score_channel='A_j') for r in early)
    split_keys = {}
    maximum_errors = defaultdict(float)
    groups = defaultdict(list)
    for run in runs:
        train, test = set(run['train_states']), set(run['test_states'])
        assert len(train) == run['budget'] and len(test) == 64-run['budget']
        assert train | test == set(range(64)) and not train & test and {0, 63} <= train
        key = run['budget'], run['seed']
        partition = tuple(sorted(train)), tuple(sorted(test))
        assert split_keys.setdefault(key, partition) == partition
        model, page, channel = run['archive_model'], run['page'], run['score_channel']
        computed = kernel_reconstruction(cubes[model, page, channel], run)
        archived = run['methods']['kernelshap']
        for metric, value in computed.items():
            if value is None:
                assert archived[metric] is None
            else:
                error = abs(value-archived[metric])
                maximum_errors[metric] = max(maximum_errors[metric], error)
                assert error < 1e-8, (model, page, channel, key, metric, error)
        if 'n_valid_decisions' in archived:
            assert archived['n_valid_decisions'] == computed['n_eligible_states']
            assert archived['n_abstentions'] == 0
        if run['split'] == 'transfer':
            groups[model, channel, run['budget'], page].append(run)
    summaries = defaultdict(list)
    page_rows = []
    for (model, channel, budget, page), rows in sorted(groups.items()):
        assert len(rows) == 20
        entry = {'model': model, 'channel': channel, 'budget': budget, 'page': page}
        for method in ('reported', 'affine', 'contextcite', 'kernelshap', 'pairwise'):
            vals = [r['methods'][method]['selection_accuracy'] for r in rows
                    if r['methods'][method]['selection_accuracy'] is not None]
            entry[method] = float(np.mean(vals)) if vals else None
        entry['eligible_seed_state_decisions'] = sum(r['methods']['kernelshap']['n_eligible_states'] for r in rows)
        entry['defined_seeds'] = sum(r['methods']['kernelshap']['selection_accuracy'] is not None for r in rows)
        if model in analyses:
            stored = [r for r in analyses[model]['score_channels'][channel]['page_averages']
                      if r['page'] == page and r['budget'] == budget]
            assert len(stored) == 1
            for method in ('reported', 'affine', 'contextcite', 'kernelshap', 'pairwise'):
                assert abs(entry[method]-stored[0]['methods'][method]['selection_accuracy']) < 1e-12
        summaries[model, channel, budget].append(entry)
        page_rows.append(entry)
    table_rows = []
    for (model, channel, budget), rows in sorted(summaries.items()):
        table = {'model': model, 'channel': channel, 'budget': budget, 'n_pages': len(rows)}
        for method in ('reported', 'affine', 'contextcite', 'kernelshap', 'pairwise'):
            table[method] = float(np.mean([r[method] for r in rows if r[method] is not None]))
        table['eligible_seed_state_decisions'] = sum(r['eligible_seed_state_decisions'] for r in rows)
        table_rows.append(table)
    costs = []
    for (budget, seed), (train, test) in sorted(split_keys.items()):
        structural = [s for s in test if s.bit_count() >= 2]
        costs.append({'budget': budget, 'seed': seed, 'n_test': len(test),
                      'n_potentially_selectable_test': len(structural),
                      'exact_cached_all_test': len(closure(test)),
                      'exact_cached_potentially_selectable': len(closure(structural)),
                      'exact_additional_after_training_all_test': len(closure(test)-set(train)),
                      'exact_additional_after_training_potentially_selectable': len(closure(structural)-set(train)),
                      'surrogate_support_queries': budget,
                      'offline_complete_support_archive': 64})
    cost_summary = {}
    for budget in (16, 32, 48):
        rows = [r for r in costs if r['budget'] == budget]
        cost_summary[budget] = {key: descriptive([r[key] for r in rows]) for key in rows[0]
                                if key not in ('seed', 'budget')}
    prompts = literal_constants('src/blackbox_eval/run_absolute_control.py', ['NOCTX_SYSTEM', 'NOCTX_SUFFIX'])
    prompts.update(literal_constants('src/blackbox_eval/engines.py', ['SYSTEM']))
    spec = literal_constants('src/evidence_state/realweb_data.py', ['SPEC'])['SPEC']
    prompts['early_development_answer_strings'] = {page: {'credit_candidate': s['ref_answer'],
                                                        'support_statement_spec': s['statement']}
                                                   for page, s in spec.items()}
    for path in ['src/blackbox_eval/run_realweb.py', 'src/blackbox_eval/run_realweb_extension.py',
                 'experiments/www/run_web_eval.py', 'experiments/www/vendor_inputs.py',
                 'experiments/www/frozen_cohort.py', 'paper/archive/loose_files/benchmark_realpage_attribution.py']:
        read(path)
    result = {'passed': True, 'scope': 'Archived results only; no inference or resampling',
              'kernelshap_runs_independently_reconstructed': len(runs),
              'kernelshap_max_absolute_errors': dict(maximum_errors),
              'kernelshap_solver': 'Eliminate sixth coefficient with efficiency constraint; weighted least squares on remaining five',
              'selection_definition': 'Test states with >=2 present units and positive maximum true half-removal effect; equal credit across predicted ties and all true maximizers within absolute1e-10',
              'aggregation': 'Mean over defined20seeds within each page, then equal page means; all support pages retained',
              'cost_definition': 'Distinct union of current configurations and their single-present-unit removal neighbors, with support-score caching across fixed page/question/reference',
              'cost_summary': cost_summary, 'cost_runs': costs, 'baseline_selection': table_rows,
              'baseline_page_averages': page_rows, 'prompts': prompts,
              'source_sha256': SOURCES,
              'interpretation': ['One fresh configuration withm present units needsm+1support calls; if current support already cached,m additional calls.',
                                 'Full support archive uses64calls perpage/question/reference; two token spans share each forward pass.',
                                 'AtB32 the model uses32 support observations to predict many unqueried configurations; exact cached deletion has its own union cost.',
                                 'AtB48 cached exact deletion can cost less than the48training queries; no universal amortization or wallclock claim follows.',
                                 'Reported-credit generation is a separate channel and is not counted as a support query.',
                                 'KernelSHAP is an adapted global weighted coalition baseline, evaluated on conditional removal rankings.']}
    (OUT/'cost_baseline_prompt_20261015.json').write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n', encoding='utf8')
    with (OUT/'cost_baseline_prompt_20261015.csv').open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=list(table_rows[0])); writer.writeheader(); writer.writerows(table_rows)
    md = ['# Query-cost, prompt and baseline audit', '', f'Independent KernelSHAP reconstruction: {len(runs)} archived runs; all checks passed.', '',
          '## Cached exact deletion versus surrogate queries', '',
          '| B | Held-out states | Exact cached all states (mean; range) | Exact cached states with >=2present (mean; range) |',
          '|---|---:|---:|---:|']
    for b, row in cost_summary.items():
        a, c = row['exact_cached_all_test'], row['exact_cached_potentially_selectable']
        md.append(f"| {b} | {64-b} | {a['mean']:.2f}; {a['min']}–{a['max']} | {c['mean']:.2f}; {c['min']}–{c['max']} |")
    md += ['', 'The structurally eligible set is fixed without looking at observed support signs. Positive-effect eligibility is checked only after measuring effects. Costs count distinct support-scoring inputs for a fixed page, question and reference; they exclude offline ground-truth collection from the surrogate fitting budget.', '',
           '## Exact final reported-credit instruction', '', '**System**', '', '```text', prompts['NOCTX_SYSTEM'], '```', '',
           '**User content**: six tagged evidence blocks in display order, then `Question: {question}`, then:', '', '```text', prompts['NOCTX_SUFFIX'], '```', '',
           'Text blocks use `[EV-i] (text)`, captions `(caption)`, tables `(table)`; image/chart tags precede the corresponding image payload. The placeholder `{ans}` is the literal fixed candidate string.', '',
           'Five later readers and the cross-site cohort use `statement`. Early development credit uses `ref_answer`, with the actual strings retained in the JSON; early transfer uses `statement`. Early greedy generation has a120-token cap; later readers use200. Pixtral moves the same system instruction into the first user content block; Smol uses typed content; Phi uses native roles and `<nothink>`.', '',
           '## Support-scoring instruction', '', '```text', prompts['SYSTEM'], '```', '',
           'The same tagged blocks and question are supplied; the fixed response is teacher-forced. Whole-assistant and reference-only averages are extracted from the same forward pass.', '',
           '## KernelSHAP and paired baseline results', '',
           'Accuracy averages seeds within pages before averaging pages. Original transfer cohort has12pages; multisite has24. Early two readers have whole-span archives here; five later readers and both multisite readers have both spans.', '',
           '| Reader/cohort | Span | B | Reported | Affine | ContextCite | KernelSHAP | Pairwise |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    for row in table_rows:
        md.append('| '+f"{row['model']} | {row['channel']} | {row['budget']} | "+' | '.join(f"{row[m]:.3f}" for m in ('reported','affine','contextcite','kernelshap','pairwise'))+' |')
    md += ['', '## Provenance', '', 'The JSON records the hash of every read archive and source file, all60distinct splits, page averages, denominator totals and numerical reconstruction errors. No experimental archive was changed.', '']
    (OUT/'cost_baseline_prompt_20261015.md').write_text('\n'.join(md), encoding='utf8')
    print(json.dumps({'passed': True, 'runs': len(runs), 'max_errors': dict(maximum_errors), 'cost_summary': cost_summary}, indent=2))


if __name__ == '__main__':
    main()
