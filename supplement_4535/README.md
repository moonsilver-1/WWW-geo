# Response-aligned evidence selection — expanded evaluation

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
- The public release omits downloaded weights, third-party page assets, private correspondence, system logs and credentials. The page index omits raw blocks. GPU reruns and some offline policy searches require the original page assets or cached completions. Some retrospective scripts also require the original submission archives. The checks above use the included measurements.
