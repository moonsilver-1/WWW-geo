# Response-aligned evidence selection — expanded evaluation

**[Validation guide and supporting tables](validation/README.md)** covers the new 200-page evaluation, cross-validated variants, eight-block sensitivity, forced human-state holdouts, source recovery and measured costs. The earlier tables below describe the original protocols.

[实验结果总汇](rebuttal_4535/实验结果总汇.md) · [Human evidence comparison](results/rebuttal4535/annotation/selectors/README_zh.md) · [Budget and capacity checks](rebuttal_4535/selection/README.md)

Run the checks from this directory in Python 3.10+ with NumPy, SciPy and scikit-learn. The checks require no GPU or network access.

```sh
python -B verify_release.py
python -B experiments/rebuttal4535/human_selectors.py
python -B experiments/rebuttal4535/aggregate_cubes.py --runs results/rebuttal4535/qa_audit/final/cubes.jsonl --out replay/cubes --workers 2
```

The first command checks coverage and recomputes generation hits. The second regenerates the human comparison CSVs. The third reruns the larger fixed-reference evaluation from saved measurements. Keep the two QA protocols separate. The full-page draft sees all six blocks before selection. Direct-answer comparisons and policy searches reused pages and are exploratory.

- `experiments/rebuttal4535` contains data preparation, inference, attribution, QA scoring and statistical analysis code. The alternative worker under `runtime` preserves a deployed revision. Paths in machine-specific launch scripts are placeholders.
- `results/rebuttal4535/qa_audit/final` contains fixed-reference cubes and original QA runs. The third reader is in `qa_audit/intern_final`. The original model names and revisions appear in the records.
- `results/rebuttal4535/measurements` contains additional direct-answer, short-answer, eight-block and removal records. `annotation` contains anonymous voting data and comparison tables. Answer aliases are lexical checks.
- The public release omits downloaded weights, third-party page assets, private correspondence, system logs and credentials. The page index omits raw blocks. GPU reruns and some offline policy searches require the original page assets or cached completions.

## Offline calculations

Run from this directory with Python 3.10+, NumPy, SciPy and scikit-learn. The replay uses compressed input files with SHA-256 checks and runs in a temporary directory. Output tables go to `replay/original`. To run all six groups, omit `--only`.

| Command | Calculation |
|---|---|
| `python -B replay_original.py --only calibration` | Fitted slopes, zero counts, signed correlations, mean squared positive correlation, inconsistency floor, and error shares before and after calibration |
| `python -B replay_original.py --only decomposition` | Orthogonal projection, calibration scale and repair diagnostics |
| `python -B replay_original.py --only selection` | Seven readers, budget crossovers, intercept sensitivity, slope variance, matched capacity and adaptive order |
| `python -B replay_original.py --only cost` | Cached deletion cost across 60 splits, prompt checks and independent reconstruction of 18,720 KernelSHAP runs |
| `python -B replay_original.py --only checks` | Evidence carriers, invalid outputs and retention checks |
| `python -B replay_original.py --only cohorts` | URL overlap, page-group intervals, greedy generations and answer-bearing source recovery |
| `python -B qa_counts.py` | [Paired QA counts](results/qa_counts.csv) for alias hits and exact match, with full-page counts, pointwise bootstrap intervals and unadjusted two-sided exact McNemar tests |

The source-recovery replay uses frozen lexical-match flags and verifies slot order. It cannot check the source page text or recompute the flags from the original HTML. The ranking cost counts distinct deletion neighbors across configurations on a page. A single configuration has at most six such neighbors. The QA counts use one paired outcome per page. The direct-answer policy was explored on these same pages.
